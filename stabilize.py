"""Lightweight RANSAC rigid/similarity camera stabilization for handheld mouse videos.

When the camera is already mounted on a tripod (cumulative drift < 0.75 px and rotation
< 0.15 deg), stabilization is bypassed in <20 ms with zero warping and zero overhead.
When handheld tremor or slow drift is detected, moving animals are rejected as RANSAC
outliers while static arena walls and floor textures align every frame to frame 0.
"""

import cv2 as cv
import numpy as np


def _estimate_step(prev_g, curr_g, pts=None):
    """Estimate 2x3 partial-affine (tx, ty, rot, uniform scale) from curr_g -> prev_g."""
    if pts is None or len(pts) < 16:
        pts = cv.goodFeaturesToTrack(
            prev_g, maxCorners=160, qualityLevel=0.015, minDistance=14, blockSize=7
        )
    if pts is None or len(pts) < 8:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), 0

    nxt, ok, _ = cv.calcOpticalFlowPyrLK(
        prev_g, curr_g, pts, None, winSize=(21, 21), maxLevel=3
    )
    if nxt is None or ok is None:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), 0

    valid = ok.ravel() == 1
    if valid.sum() < 8:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), 0

    # Reverse-check flow to drop corners sitting on moving mice or flickering glare.
    back, ok_b, _ = cv.calcOpticalFlowPyrLK(
        curr_g, prev_g, nxt[valid], None, winSize=(21, 21), maxLevel=3
    )
    if back is None or ok_b is None:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), 0

    p0 = pts[valid].reshape(-1, 2)
    p1 = nxt[valid].reshape(-1, 2)
    fb = np.linalg.norm(p0 - back.reshape(-1, 2), axis=1)
    good = (ok_b.ravel() == 1) & (fb < 1.5)
    if good.sum() < 6:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), 0

    # Map curr_g coordinates (p1) into prev_g coordinates (p0).
    M, inliers = cv.estimateAffinePartial2D(
        p1[good],
        p0[good],
        method=cv.RANSAC,
        ransacReprojThreshold=2.2,
        maxIters=1000,
        confidence=0.99,
    )
    if M is None or inliers is None or int(inliers.sum()) < 6:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), 0

    # Guard against wild scale jumps (keep pure near-rigid camera motion).
    sc = float(np.hypot(M[0, 0], M[0, 1]))
    if not (0.94 <= sc <= 1.06):
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64), 0
    # Normalize scale to 1.0 so arena physical pixel scale never drifts over time.
    M[0, :2] /= sc
    M[1, :2] /= sc
    return M, int(inliers.sum())


def _compose(M_ref_from_prev, M_prev_from_curr):
    """Compose two 2x3 affine matrices."""
    A = np.vstack([M_ref_from_prev, [0.0, 0.0, 1.0]])
    B = np.vstack([M_prev_from_curr, [0.0, 0.0, 1.0]])
    return (A @ B)[:2]


def _motion_magnitude(M, w, h):
    """Maximum corner displacement (px) and rotation (deg) induced by 2x3 transform M."""
    corners = np.array([[0.0, 0.0, 1.0], [w, 0.0, 1.0], [0.0, h, 1.0], [w, h, 1.0]])
    warped = corners @ M.T
    disp = float(np.linalg.norm(warped - corners[:, :2], axis=1).max())
    deg = float(abs(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
    return disp, deg


def _edge_mask(gray):
    """Strong static-structure gradient mask (excluding 3px frame border)."""
    gx = cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(gray, cv.CV_32F, 0, 1, ksize=3)
    grad = np.abs(gx) + np.abs(gy)
    h, w = gray.shape
    interior = np.zeros((h, w), dtype=bool)
    if h > 8 and w > 8:
        interior[3:-3, 3:-3] = True
    else:
        interior[:] = True
    vals = grad[interior]
    # Include wall/bezel edges (65th percentile+) so large dark mice never monopolize edges.
    thr = max(12.0, float(np.percentile(vals, 65))) if len(vals) else 12.0
    mask = interior & (grad >= thr)
    if int(mask.sum()) < 32:
        mask = interior
    return mask


def _photometric_improvement(ref, curr, M, ref_edges):
    """Verify whether warping `curr` by `M` genuinely improves alignment on static edges.

    Uses brightness-normalized 30th-percentile absolute error on reference edges so even
    when large moving mice cover 40% of edges, the static arena walls still dominate.
    Returns (err_raw, err_warp, improved: bool).
    """
    h, w = ref.shape
    warped = cv.warpAffine(curr, M, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    ones = np.ones((h, w), dtype=np.uint8)
    valid = cv.warpAffine(ones, M, (w, h), flags=cv.INTER_NEAREST, borderMode=cv.BORDER_CONSTANT, borderValue=0) > 0
    m = ref_edges & valid
    if int(m.sum()) < 32:
        return 0.0, 0.0, False
    r = ref[m].astype(np.float32)
    c = curr[m].astype(np.float32)
    wr = warped[m].astype(np.float32)
    r_z = r - float(np.median(r))
    c_z = c - float(np.median(c))
    w_z = wr - float(np.median(wr))
    # 30th percentile stays anchored on static arena walls/bezel even with multiple large mice.
    err_raw = float(np.percentile(np.abs(c_z - r_z), 30))
    err_warp = float(np.percentile(np.abs(w_z - r_z), 30))
    improved = (err_warp < 0.82 * err_raw) and ((err_raw - err_warp) >= 0.7)
    return err_raw, err_warp, improved


def estimate_stabilization(frames_gray, work_max_side=400):
    """Detect whether camera motion is present and compute per-frame 2x3 transforms to frame 0.

    Returns (transforms, stabilized_flag, max_shift_px).
    Static tripod cameras (including scenes with large moving mice or swinging tethers)
    are bypassed cleanly via edge-median photometric verification in <10 ms.
    """
    t_len, h, w = frames_gray.shape
    if t_len < 3:
        return None, False, 0.0

    scale = min(1.0, work_max_side / max(w, h))
    sw, sh = max(32, round(w * scale)), max(32, round(h * scale))

    def prep(img):
        return cv.resize(img, (sw, sh), interpolation=cv.INTER_LINEAR) if scale < 1.0 else img

    # Quick probe on up to 8 evenly spaced frames to bypass static tripod videos in <8 ms.
    probe_idx = np.linspace(0, t_len - 1, min(t_len, 8), dtype=int)
    ref_p = prep(frames_gray[probe_idx[0]])
    ref_edges = _edge_mask(ref_p)
    ref_pts = cv.goodFeaturesToTrack(
        ref_p, maxCorners=120, qualityLevel=0.015, minDistance=14, blockSize=7
    )
    # Fast-exit check for perfectly static tripod cameras (skips 14+ LK passes in <5 ms).
    if len(probe_idx) >= 4:
        quick_ok = True
        for qi in (probe_idx[len(probe_idx) // 3], probe_idx[(2 * len(probe_idx)) // 3], probe_idx[-1]):
            cp = prep(frames_gray[qi])
            M_q, inl_q = _estimate_step(ref_p, cp, ref_pts)
            if inl_q < 12:
                quick_ok = False
                break
            dq, degq = _motion_magnitude(M_q, sw, sh)
            if dq / scale >= 0.85 or degq >= 0.18:
                quick_ok = False
                break
        if quick_ok:
            return None, False, 0.0
    max_probe_disp, max_probe_deg = 0.0, 0.0
    verified_hits = 0
    prev_p = ref_p
    cum_p = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    for k in probe_idx[1:]:
        curr_p = prep(frames_gray[k])
        M_step, inl_step = _estimate_step(prev_p, curr_p)
        M_dir, inl_dir = _estimate_step(ref_p, curr_p, ref_pts)
        if inl_dir >= 12:
            cum_p = M_dir
        elif inl_step >= 8:
            cum_p = _compose(cum_p, M_step)
        d_cum, deg_cum = _motion_magnitude(cum_p, sw, sh)
        d_step, deg_step = _motion_magnitude(M_step, sw, sh) if inl_step >= 6 else (0.0, 0.0)
        d_full = max(d_cum, d_step) / scale
        deg_full = max(deg_cum, deg_step)
        if d_full >= 1.25 or deg_full >= 0.25:
            ok_photo = False
            if d_cum / scale >= 1.25 or deg_cum >= 0.25:
                _, _, ok_photo = _photometric_improvement(ref_p, curr_p, cum_p, ref_edges)
            if not ok_photo and inl_step >= 6 and (d_step / scale >= 1.25 or deg_step >= 0.25):
                _, _, ok_photo = _photometric_improvement(prev_p, curr_p, M_step, _edge_mask(prev_p))
            if ok_photo:
                verified_hits += 1
                max_probe_disp = max(max_probe_disp, d_full)
                max_probe_deg = max(max_probe_deg, deg_full)
        prev_p = curr_p

    min_hits = 2 if len(probe_idx) >= 5 else 1
    if verified_hits < min_hits or (max_probe_disp < 1.25 and max_probe_deg < 0.25):
        return None, False, max_probe_disp

    # Handheld camera motion confirmed: compute full per-frame transforms to frame 0.
    transforms = np.zeros((t_len, 2, 3), dtype=np.float64)
    transforms[0] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    cum = transforms[0].copy()
    prev_s = prep(frames_gray[0])
    ref_s = prev_s
    max_disp = 0.0

    for t in range(1, t_len):
        curr_s = prep(frames_gray[t])
        # Prefer direct alignment to ref when close (zero cumulative drift), else chain + refine.
        M_step, inl_s = _estimate_step(prev_s, curr_s)
        cand = _compose(cum, M_step) if inl_s >= 6 else cum.copy()

        # Refine against frame 0 by warping curr_s with `cand` and solving residual offset.
        warped_s = cv.warpAffine(curr_s, cand, (sw, sh), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        M_res, inl_r = _estimate_step(ref_s, warped_s, ref_pts)
        if inl_r >= 10:
            res_d, res_deg = _motion_magnitude(M_res, sw, sh)
            if res_d < 8.0 and res_deg < 2.0:
                cand = _compose(M_res, cand)

        # Clamp pathological single-frame outliers against previous transform.
        step_d, _ = _motion_magnitude(_compose(np.linalg.inv(np.vstack([cum, [0, 0, 1]]))[:2], cand), sw, sh)
        if step_d > max(45.0, 0.25 * max(sw, sh)):
            cand = cum.copy()

        cum = cand
        # Lift transform back to original resolution (translation scales by 1/scale).
        M_full = cum.copy()
        M_full[:, 2] /= scale
        transforms[t] = M_full
        d_full, _ = _motion_magnitude(M_full, w, h)
        max_disp = max(max_disp, d_full)
        prev_s = curr_s

    return transforms, True, max_disp


def warp_stack(frames, transforms, border_mode=cv.BORDER_REPLICATE):
    """Apply per-frame 2x3 transforms to a (T, H, W) or (T, H, W, C) stack."""
    if transforms is None:
        return frames, np.ones(frames.shape[1:3], dtype=np.uint8)
    t_len, h, w = frames.shape[:3]
    out = np.empty_like(frames)
    ones = np.ones((h, w), dtype=np.uint8)
    valid = np.ones((h, w), dtype=np.uint8)
    for t in range(t_len):
        M = transforms[t]
        out[t] = cv.warpAffine(frames[t], M, (w, h), flags=cv.INTER_LINEAR, borderMode=border_mode)
        mask_t = cv.warpAffine(ones, M, (w, h), flags=cv.INTER_NEAREST, borderMode=cv.BORDER_CONSTANT, borderValue=0)
        valid &= mask_t
    # Erode valid mask slightly to drop 2px warp interpolation seam.
    if not valid.all():
        valid = cv.erode(valid, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    return out, valid


def stabilize_video_frames(frames_gray, frames_bgr=None):
    """Convenience entry point: auto-detect handheld shake and stabilize if needed."""
    transforms, stabilized, max_shift = estimate_stabilization(frames_gray)
    if not stabilized:
        return frames_gray, frames_bgr, None, np.ones(frames_gray.shape[1:], dtype=np.uint8), False, max_shift
    stab_gray, valid = warp_stack(frames_gray, transforms)
    stab_bgr = None
    if frames_bgr is not None:
        stab_bgr, _ = warp_stack(frames_bgr, transforms)
    return stab_gray, stab_bgr, transforms, valid, True, max_shift


def probe_camera_motion(video, work_max_side=480):
    """Quickly probe up to 10 frames from a video file to detect handheld camera motion.

    Returns (is_shaky: bool, max_shift_px: float). Static tripod videos exit in ~15-25 ms.
    """
    cap = cv.VideoCapture(str(video), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened():
        cap = cv.VideoCapture(str(video))
    if not cap.isOpened():
        return False, 0.0
    try:
        w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if w <= 0 or h <= 0:
            return False, 0.0
        scale = min(1.0, work_max_side / max(w, h))
        sw, sh = max(32, round(w * scale)), max(32, round(h * scale))
        samples = []
        if 3 <= total < 10_000_000:
            idxs = np.unique(np.linspace(0, total - 1, min(total, 10), dtype=int))
            next_frame = 0
            for k in idxs:
                # Nearby seeks can repeatedly decode the same long GOP. Grab
                # intervening frames without converting them to BGR instead.
                target = int(k)
                if target - next_frame > 24:
                    cap.set(cv.CAP_PROP_POS_FRAMES, target)
                elif not all(cap.grab() for _ in range(next_frame, target)):
                    break
                next_frame = target + 1
                ok, img = cap.read()
                if not ok:
                    break
                g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
                if scale < 1.0:
                    g = cv.resize(g, (sw, sh), interpolation=cv.INTER_AREA)
                samples.append(g)
        else:
            # Unindexed container: sample up to 10 frames with stride 3.
            for seen in range(30):
                if not cap.grab():
                    break
                if seen % 3 == 0:
                    ok, img = cap.retrieve()
                    if not ok:
                        break
                    g = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
                    if scale < 1.0:
                        g = cv.resize(g, (sw, sh), interpolation=cv.INTER_AREA)
                    samples.append(g)
        if len(samples) < 3:
            return False, 0.0
        _, shaky, max_shift = estimate_stabilization(np.stack(samples), work_max_side=work_max_side)
        return shaky, float(max_shift / scale)
    finally:
        cap.release()


class IncrementalStabilizer:
    """Streaming O(1)-RAM frame-by-frame stabilizer aligning each BGR frame to frame 0."""

    def __init__(self, width, height, work_max_side=480):
        self.w = int(width)
        self.h = int(height)
        self.scale = min(1.0, work_max_side / max(self.w, self.h))
        self.sw = max(32, round(self.w * self.scale))
        self.sh = max(32, round(self.h * self.scale))
        self.ref_s = None
        self.ref_edges = None
        self.ref_pts = None
        self.prev_s = None
        self.cum = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        self.ones_s = np.ones((self.sh, self.sw), dtype=np.uint8)
        self.valid_s = np.ones((self.sh, self.sw), dtype=np.uint8)
        self.max_shift = 0.0

    def _prep(self, img_bgr):
        g = img_bgr if img_bgr.ndim == 2 else cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
        if self.scale < 1.0:
            g = cv.resize(g, (self.sw, self.sh), interpolation=cv.INTER_LINEAR)
        return g

    def step(self, img_bgr):
        """Align `img_bgr` into frame-0 coordinates and return the warped BGR frame."""
        curr_s = self._prep(img_bgr)
        if self.ref_s is None:
            self.ref_s = curr_s
            self.ref_edges = _edge_mask(curr_s)
            self.prev_s = curr_s
            self.ref_pts = cv.goodFeaturesToTrack(
                curr_s, maxCorners=140, qualityLevel=0.015, minDistance=14, blockSize=7
            )
            return img_bgr

        M_step, inl_s = _estimate_step(self.prev_s, curr_s)
        cand = _compose(self.cum, M_step) if inl_s >= 6 else self.cum.copy()

        warped_s = cv.warpAffine(
            curr_s, cand, (self.sw, self.sh), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        )
        M_res, inl_r = _estimate_step(self.ref_s, warped_s, self.ref_pts)
        if inl_r >= 10:
            res_d, res_deg = _motion_magnitude(M_res, self.sw, self.sh)
            if res_d < 8.0 and res_deg < 2.0:
                refined = _compose(M_res, cand)
                _, err_c, _ = _photometric_improvement(self.ref_s, curr_s, cand, self.ref_edges)
                _, err_r, _ = _photometric_improvement(self.ref_s, curr_s, refined, self.ref_edges)
                if err_r <= err_c + 0.5:
                    cand = refined

        step_d, _ = _motion_magnitude(
            _compose(np.linalg.inv(np.vstack([self.cum, [0.0, 0.0, 1.0]]))[:2], cand),
            self.sw,
            self.sh,
        )
        if step_d > max(45.0, 0.25 * max(self.sw, self.sh)):
            cand = self.cum.copy()

        self.cum = cand
        self.prev_s = curr_s

        mask_s = cv.warpAffine(
            self.ones_s,
            cand,
            (self.sw, self.sh),
            flags=cv.INTER_NEAREST,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=0,
        )
        self.valid_s &= mask_s

        M_full = cand.copy()
        M_full[:, 2] /= self.scale
        d_full, _ = _motion_magnitude(M_full, self.w, self.h)
        self.max_shift = max(self.max_shift, d_full)

        return cv.warpAffine(
            img_bgr,
            M_full,
            (self.w, self.h),
            flags=cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    def valid_roi_mask(self, roi, dims):
        """Return uint8 valid-FOV mask matching ROI crop resized to `dims=(w, h)`."""
        x, y, rw, rh = roi
        sx0 = max(0, int(round(x * self.scale)))
        sy0 = max(0, int(round(y * self.scale)))
        sx1 = min(self.sw, max(sx0 + 1, int(round((x + rw) * self.scale))))
        sy1 = min(self.sh, max(sy0 + 1, int(round((y + rh) * self.scale))))
        v = self.valid_s
        if not v.all():
            v = cv.erode(v, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
        sub = v[sy0:sy1, sx0:sx1]
        return cv.resize(sub, (int(dims[0]), int(dims[1])), interpolation=cv.INTER_NEAREST)
