"""Automatic arena discovery, background modeling, scale/count estimation and blob scoring.

All inference stays in pure NumPy + OpenCV with zero neural network dependencies.
Candidate blob scoring uses a compact linear feature head (`BLOB_WEIGHTS`) whose
weights can be calibrated offline against a pretrained teacher detector.
"""

import base64
from functools import lru_cache
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from stabilize import stabilize_video_frames


_STUDIO_YUV_FOURCCS = frozenset(
    cv.VideoWriter_fourcc(*code)
    for code in ("I420", "YV12", "422P", "444P", "NV12", "NV21")
)
_RAW_LUMA_FOURCCS = _STUDIO_YUV_FOURCCS | frozenset(
    cv.VideoWriter_fourcc(*code) for code in ("Y800", "GREY", "Y8  ")
)
_STUDIO_LUT = np.clip((np.arange(256) - 16) * (255.0 / 219.0), 0, 255).astype(np.uint8)


def raw_studio_lut(cap, frame):
    """Return studio-to-full luma LUT when raw decode emits limited-range YUV [16..235]."""
    if frame is None or frame.ndim != 2:
        return None
    if cap.get(cv.CAP_PROP_CODEC_PIXEL_FORMAT) not in _STUDIO_YUV_FOURCCS:
        return None
    sub = frame[::4, ::4]
    if int(sub.min()) >= 14 and int(sub.max()) <= 238:
        return _STUDIO_LUT
    return None


def open_capture(video, width_hint=0, *, raw_gray=False):
    """Open VideoCapture with RAM-aware adaptive FFmpeg decode threads.

    When `raw_gray=True`, sets `CAP_PROP_CONVERT_RGB=0` to decode the native Y-luma
    plane directly without sws_scale BGR24 allocation (1.5-2x faster and -5..12 MB RAM).
    """
    env_th = os.environ.get("MOUTRACE_DECODE_THREADS")
    if env_th is not None:
        nth = max(1, int(env_th))
    else:
        cpus = os.cpu_count() or 1
        if cpus <= 2 or width_hint >= 1000:
            nth = 1
        else:
            nth = min(3, cpus)
    try:
        cv.utils.logging.setLogLevel(cv.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass
    cap = cv.VideoCapture(str(video), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, nth])
    if not cap.isOpened():
        cap = cv.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("decode")
    # With packed RGB, some decoders return the first width bytes of each
    # row as a gray image. Use the native plane only for planar 8-bit luma layouts.
    if raw_gray and cap.get(cv.CAP_PROP_CODEC_PIXEL_FORMAT) in _RAW_LUMA_FOURCCS:
        cap.set(cv.CAP_PROP_CONVERT_RGB, 0)
    return cap


def frame_to_gray(img, h, w):
    """Zero-copy Y-plane extraction for raw YUV/gray frames, with safe BGR fallback."""
    if img.ndim == 2:
        if img.shape[0] >= h and img.shape[1] == w:
            return img[:h, :w]
        return img
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:h, :w, 0]
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# Compact 10-feature linear scorer (44 bytes) distilled offline from a
# two-detector ensemble — DeepLabCut SuperAnimal-TopViewMouse
# FasterRCNN-ResNet50-FPN-v2 (173 MB) + FasterRCNN-MobileNetV3-Large-FPN (76 MB) —
# across 4 real multi-lab datasets with complete-frame zero-false-negative
# labeling and physical sign constraints.
# Features: [rel_contrast, peak_contrast, solidity, aspect_ok, area_fit,
#            edge_sharp, uniformity, motion_support, interior_score, ring_contrast]
BLOB_WEIGHTS = np.array(
    [1.3787, 1.8763, 0.1500, 1.3416, 2.8338, 0.3295, -0.4641, 0.5585, 0.6777, 1.3281],
    dtype=np.float32,
)
BLOB_BIAS = -6.5552


@lru_cache(maxsize=64)
def disk(diameter):
    d = max(3, int(diameter) | 1)
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (d, d))


def components(mask):
    """Label foreground, accumulating exact pixel counts only inside its bounding boxes.

    Under eight-connectivity, the outer contours give one box per component.
    A hole can contain a separate foreground island. Count by label to exclude it.
    The background stats row is deliberately unused.
    """
    count, labels = cv.connectedComponents(mask)
    if count > 64:  # Dense clutter favors a single native stats pass.
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
        return labels, stats
    stats = np.zeros((count, 5), np.int32)
    if count > 1:
        contours, tree = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
        for k in np.flatnonzero(tree[0, :, 3] < 0):
            contour = contours[k]
            x, y, w, h = cv.boundingRect(contour)
            u, v = contour[0, 0]
            label = labels[v, u]
            same = labels[y:y + h, x:x + w] == label
            stats[label] = x, y, w, h, cv.countNonZero(same.view(np.uint8))
    return labels, stats


def _order_stat(arr, q, strip=48):
    """Exact percentile along axis 0 computed in row strips to cap temporary RAM (<3 MB)."""
    n = len(arr)
    k = int(np.clip(round((n - 1) * q / 100.0), 0, n - 1))
    if arr.ndim < 2 or arr.shape[1] <= strip or arr.nbytes <= 2_000_000:
        return np.partition(arr, k, axis=0)[k]
    h = arr.shape[1]
    out = np.empty(arr.shape[1:], dtype=arr.dtype)
    for y0 in range(0, h, strip):
        y1 = min(h, y0 + strip)
        out[y0:y1] = np.partition(arr[:, y0:y1], k, axis=0)[k]
    return out


def _order_stat_norm(gray, shifts, q, strip=48):
    """Exact exposure-normalized temporal percentile without copying a full 3D float32 stack."""
    if not np.any(shifts):
        return _order_stat(gray, q, strip=strip).astype(np.float32)
    n, h, w = gray.shape
    k = int(np.clip(round((n - 1) * q / 100.0), 0, n - 1))
    out = np.empty((h, w), dtype=np.float32)
    sh = shifts[:, None, None]
    for y0 in range(0, h, strip):
        y1 = min(h, y0 + strip)
        sub = gray[:, y0:y1].astype(np.float32)
        sub -= sh
        np.clip(sub, 0.0, 255.0, out=sub)
        out[y0:y1] = np.partition(sub, k, axis=0)[k]
    return out


def _indexed_gray(video, fps, targets, source_shape, dims):
    """Decode only needed keyframe runs on local, constant-rate, non-reordered video."""
    path = Path(video)
    if path.suffix.lower() not in (".avi", ".mp4") or not path.is_file():
        return None
    # In raw mode grab() advances packets without decompressing any frame.
    raw = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_FORMAT, -1, cv.CAP_PROP_N_THREADS, 1])
    spans = []
    key = -1
    try:
        for i in range(targets[-1] + 1):
            if not raw.grab() or raw.get(cv.CAP_PROP_PTS) != i:
                return None
            if raw.get(cv.CAP_PROP_LRF_HAS_KEY_FRAME):
                key = i
            if i in targets:
                spans.append((key, i))
    finally:
        raw.release()
    if spans[0][0] != 0 or sum(b - a + 1 for a, b in spans) * 2 > targets[-1] + 1:
        return None

    # The concat demuxer seeks to the preceding keyframe. Keep the original
    # frame clock by spacing segment starts one sample interval apart. A
    # quarter-frame margin avoids rounding onto the previous keyframe.
    with TemporaryDirectory() as tmp:
        clip = Path(tmp) / ("clip" + path.suffix.lower())
        clip.symlink_to(path.absolute())
        plan = Path(tmp) / "sample.ffconcat"
        plan.write_text("ffconcat version 1.0\n" + "".join(
            f"file {clip.name}\ninpoint {(i + .25) / fps:.9f}\noutpoint {(i + .75) / fps:.9f}\n"
            f"duration {targets.step / fps:.9f}\n" for i in targets
        ), encoding="ascii")
        cap = open_capture(plan, raw_gray=True)
        try:
            samples = np.empty((len(spans), dims[1], dims[0]), np.uint8)
            for j, (a, b) in enumerate(spans):
                for i in range(a, b + 1):
                    if not cap.grab() or cap.get(cv.CAP_PROP_PTS) != i:
                        return None
                ok, img = cap.retrieve()
                if not ok or img.shape != source_shape or img.dtype != np.uint8:
                    return None
                cv.resize(img, dims, dst=samples[j], interpolation=cv.INTER_LINEAR)
            return samples
        finally:
            cap.release()


_MAX_SCAN = 1200


def _sample_video_full(video, max_frames=20, max_side=360, short=False, max_scan=_MAX_SCAN, need_bgr=False):
    """Read evenly spaced downscaled gray (+ optional sparse BGR) frames with <3 MB RAM."""
    cap = open_capture(video, width_hint=1920, raw_gray=not need_bgr)
    try:
        fps = float(cap.get(cv.CAP_PROP_FPS))
        w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if w <= 0 or h <= 0 or not np.isfinite(fps) or fps <= 0:
            raise ValueError("decode")
        if short:
            if fps > 120:
                raise ValueError("duration")
            if w * h > 4096 * 2160:
                raise ValueError("area")
            if 0 < total < 10_000_000 and total / fps > 10.5:
                raise ValueError("duration")
        elif (
            w < 1000
            and total > max_frames * 2
            and (os.cpu_count() or 1) > 2
            and not os.environ.get("MOUTRACE_DECODE_THREADS")
        ):
            cap.release()
            cap = open_capture(video, width_hint=w, raw_gray=not need_bgr)

        scale = min(1.0, max_side / max(w, h))
        sw, sh = max(2, round(w * scale)), max(2, round(h * scale))
        gray_frames = []
        bgr_frames = []
        bgr_every = max(1, max_frames // 8)
        max_short_frames = int(10.001 * fps) if short else 0
        seen = 0
        studio_lut = None
        lut_checked = False

        def push(img, idx_kept):
            nonlocal studio_lut, lut_checked
            if need_bgr:
                if scale < 1.0:
                    img = cv.resize(img, (sw, sh), interpolation=cv.INTER_LINEAR)
                gray_frames.append(cv.cvtColor(img, cv.COLOR_BGR2GRAY))
                if idx_kept == 0 or (idx_kept % bgr_every == 0 and len(bgr_frames) < 8):
                    bgr_frames.append(img)
            else:
                g = frame_to_gray(img, h, w)
                if not lut_checked:
                    lut_checked = True
                    studio_lut = raw_studio_lut(cap, g)
                if scale < 1.0:
                    g = cv.resize(g, (sw, sh), interpolation=cv.INTER_LINEAR)
                elif g.base is not None:
                    g = g.copy()
                if studio_lut is not None:
                    cv.LUT(g, studio_lut, dst=g)
                gray_frames.append(g)

        if 2 <= total <= max_frames * 2:
            raw_list = []
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                seen += 1
                if short and seen > max_short_frames:
                    raise ValueError("duration")
                if need_bgr:
                    if scale < 1.0:
                        img = cv.resize(img, (sw, sh), interpolation=cv.INTER_LINEAR)
                    raw_list.append(img)
                else:
                    g = frame_to_gray(img, h, w)
                    if not lut_checked:
                        lut_checked = True
                        studio_lut = raw_studio_lut(cap, g)
                    if scale < 1.0:
                        g = cv.resize(g, (sw, sh), interpolation=cv.INTER_LINEAR)
                    elif g.base is not None:
                        g = g.copy()
                    if studio_lut is not None:
                        cv.LUT(g, studio_lut, dst=g)
                    raw_list.append(g)
            if len(raw_list) > max_frames:
                pick = np.linspace(0, len(raw_list) - 1, max_frames, dtype=int)
                raw_list = [raw_list[i] for i in pick]
            for idx_k, im in enumerate(raw_list):
                if need_bgr:
                    gray_frames.append(cv.cvtColor(im, cv.COLOR_BGR2GRAY))
                    if idx_k == 0 or (idx_k % bgr_every == 0 and len(bgr_frames) < 8):
                        bgr_frames.append(im)
                else:
                    gray_frames.append(im)
            del raw_list
        elif total > max_frames * 2 and total < 10_000_000:
            scan_lim = total if (short or total <= max_scan) else min(total, 720)
            step = max(1, scan_lim // max_frames)
            if (not short and not need_bgr and total / fps > 10.5 and step >= 12
                    and cap.get(cv.CAP_PROP_FOURCC) in (cv.VideoWriter_fourcc(*"ffv1"), cv.VideoWriter_fourcc(*"FMP4"))):
                try:
                    targets = range(0, step * max_frames, step)
                    samples = _indexed_gray(video, fps, targets, (h, w), (sw, sh))
                except (OSError, ValueError, cv.error):
                    samples = None
                if samples is not None:
                    return samples, None, fps, (w, h), scale, total / fps
            while True:
                if not cap.grab():
                    break
                if seen % step == 0 and len(gray_frames) < max_frames:
                    ok, img = cap.retrieve()
                    if not ok:
                        break
                    push(img, len(gray_frames))
                seen += 1
                if short and seen > max_short_frames:
                    raise ValueError("duration")
                if not short and len(gray_frames) >= max_frames:
                    break
        else:
            step = max(1, int(round((10.0 * fps) / max_frames))) if short else 2
            while True:
                if not cap.grab():
                    break
                if seen % step == 0 and len(gray_frames) < max_frames:
                    ok, img = cap.retrieve()
                    if not ok:
                        break
                    push(img, len(gray_frames))
                seen += 1
                if short and seen > max_short_frames:
                    raise ValueError("duration")
                if not short and len(gray_frames) >= max_frames:
                    break

        if len(gray_frames) < 2:
            raise ValueError("decode")
        eff_total = seen if (short or total <= 0 or total >= 10_000_000) else total
        duration = eff_total / fps
        bgr_stack = np.stack(bgr_frames) if bgr_frames else None
        return np.stack(gray_frames), bgr_stack, fps, (w, h), scale, float(duration)
    finally:
        cap.release()


def sample_video(video, max_frames=20, max_side=360):
    """Read evenly spaced BGR frames for fast, low-memory scene inspection."""
    _, bgr, fps, size, scale, _ = _sample_video_full(video, max_frames=max_frames, max_side=max_side, need_bgr=True)
    return bgr, fps, size, scale


def exposure_shifts(gray):
    """Compute per-frame global illumination offset without copying the full video stack."""
    t = len(gray)
    if t < 3:
        return np.zeros(t, dtype=np.float32)
    step = max(1, min(gray.shape[1], gray.shape[2]) // 48)
    grid = gray[:, ::step, ::step].reshape(t, -1).astype(np.float32)
    ref_idx = np.linspace(0, t - 1, min(t, 15), dtype=int)
    ref = _order_stat(grid[ref_idx], 50)
    shift = np.percentile(grid - ref[None], 70, axis=1).astype(np.float32)
    if float(np.ptp(shift)) < 3.0:
        return np.zeros(t, dtype=np.float32)
    return shift


def normalize_exposure(gray):
    """Cancel global per-frame exposure / lamp flicker while preserving animal contrast."""
    shift = exposure_shifts(gray)
    f = gray.astype(np.float32)
    if not np.any(shift):
        return f
    return np.clip(f - shift[:, None, None], 0.0, 255.0)


def foreground_boost(bg_clean, arena_mask=None):
    """Precompute 2D illumination-balance multiplier once per video."""
    if arena_mask is not None and arena_mask.shape == bg_clean.shape and np.count_nonzero(arena_mask) > 64:
        floor_ref = float(np.percentile(bg_clean[arena_mask > 0], 70))
    else:
        floor_ref = float(np.percentile(bg_clean, 70))
    floor_ref = max(60.0, floor_ref)
    safe_bg = np.maximum(bg_clean, 45.0)
    boost = np.clip(np.sqrt(floor_ref / safe_bg), 0.85, 1.65)
    dark_damp = np.clip((bg_clean - 25.0) / 40.0, 0.25, 1.0)
    gain = (1.0 + (boost - 1.0) * dark_damp).astype(np.float32)
    if arena_mask is not None and arena_mask.shape == bg_clean.shape:
        gain = np.where(arena_mask > 0, gain, 0.0).astype(np.float32)
    return gain


def estimate_sensor_noise(gray):
    """Fast temporal-spatial sensor noise sigma estimate (<0.5 ms); >4.0 indicates grainy low-light video."""
    t = len(gray)
    if t < 2:
        return 0.0
    step = max(1, min(gray.shape[1], gray.shape[2]) // 64)
    # Median of |f[t] - f[t-1]| on static background pixels equals sqrt(2) * 0.6745 * sigma ~= 0.954 * sigma.
    a = gray[0, ::step, ::step].astype(np.float32)
    b = gray[min(1, t - 1), ::step, ::step].astype(np.float32)
    c = gray[min(t - 1, t // 2), ::step, ::step].astype(np.float32)
    d1 = float(np.median(np.abs(b - a)))
    d2 = float(np.median(np.abs(c - a)))
    return float(min(d1, d2) / 0.954)


def denoise_if_noisy(gray):
    """In-place light 3x3 Gaussian denoise ONLY when heavy sensor grain (sigma >= 4.0) is present."""
    sigma = estimate_sensor_noise(gray)
    if sigma < 4.0:
        return False
    for t in range(len(gray)):
        cv.GaussianBlur(gray[t], (3, 3), 0.9, dst=gray[t])
    return True


def foreground_frame(gray_t, bg_clean, gain, shift_t=0.0, dual=False, out=None, noise_floor=None):
    """Compute one illumination-balanced foreground frame in-place when `out` is provided."""
    if out is None:
        out = np.empty(bg_clean.shape, dtype=np.float32)
    np.copyto(out, gray_t, casting="unsafe")
    if shift_t:
        out -= np.float32(shift_t)
        np.clip(out, 0.0, 255.0, out=out)
    np.subtract(bg_clean, out, out=out)
    if dual:
        np.abs(out, out=out)
    np.clip(out, 0.0, 255.0, out=out)
    if noise_floor is not None:
        np.subtract(out, noise_floor, out=out)
        np.clip(out, 0.0, 255.0, out=out)
    out *= gain
    np.clip(out, 0.0, 255.0, out=out)
    return out


def detect_static_bars(bg_clean, dyn, peak_c, arena_mask=None):
    """Detect narrow, stationary ridges spanning the moving part of the arena."""
    h, w = bg_clean.shape
    min_dim = min(h, w)
    if min_dim < 64 or peak_c < 20.0:
        return None
    if arena_mask is not None and arena_mask.shape == (h, w) and np.count_nonzero(arena_mask) > 64:
        zone = cv.erode((arena_mask > 0).astype(np.uint8), disk(5)) > 0
    else:
        zone = np.zeros((h, w), dtype=bool)
        pad = max(4, min_dim // 20)
        zone[pad:-pad, pad:-pad] = True
    zone_px = int(np.count_nonzero(zone))
    if zone_px < 256:
        return None

    bg_u8 = np.clip(bg_clean, 0, 255).astype(np.uint8)
    dyn_u8 = np.clip(dyn, 0, 255).astype(np.uint8)
    bar_k = disk(max(7, min(15, int(round(min_dim * 0.05)) | 1)))
    dark_ridge = cv.morphologyEx(bg_u8, cv.MORPH_BLACKHAT, bar_k)
    bright_ridge = cv.morphologyEx(bg_u8, cv.MORPH_TOPHAT, bar_k)
    # Keep the contrast sign until after averaging. A wire tends to be
    # consistently dark or bright, whereas granular bedding alternates.
    ridge = dark_ridge.astype(np.float32) - bright_ridge
    dyn_valley = cv.morphologyEx(dyn_u8, cv.MORPH_BLACKHAT, bar_k)

    r_h = np.abs(cv.blur(ridge, (15, 1)))
    r_v = np.abs(cv.blur(ridge, (1, 15)))
    v_h = cv.blur(dyn_valley, (15, 1))
    v_v = cv.blur(dyn_valley, (1, 15))

    static_ok = zone & (dyn < max(24.0, 0.34 * peak_c))
    # Estimate the noise floor *before* sign cancellation. Otherwise even
    # modest aligned patches of bedding can clear the reduced threshold.
    energy = np.maximum(dark_ridge, bright_ridge).astype(np.float32)

    def limit(size):
        noise = float(np.median(cv.blur(energy, size)[zone]))
        return max(14, round(max(0.08 * peak_c, noise + 9)))

    thr_h, thr_v = limit((15, 1)), limit((1, 15))
    valley_thr = max(24, int(round(0.22 * peak_c)))
    cand_h = (static_ok & ((r_h >= thr_h) | (v_h >= valley_thr))).astype(np.uint8)
    cand_v = (static_ok & ((r_v >= thr_v) | (v_v >= valley_thr))).astype(np.uint8)
    if int(np.count_nonzero(cand_h)) + int(np.count_nonzero(cand_v)) < max(48, int(0.010 * zone_px)):
        return None

    line_len = max(22, int(round(0.24 * min_dim)))
    h_bars = cv.morphologyEx(cand_h, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_RECT, (line_len, 1)))
    v_bars = cv.morphologyEx(cand_v, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_RECT, (1, line_len)))
    # Propagate confirmed straight cage bars across any section transiently covered by an
    # intruder/hand (a rigid bar continues cleanly along its bg ridge `r_h/r_v >= thr`).
    if np.any(h_bars):
        row_has = h_bars.any(axis=1)
        h_bars = np.maximum(h_bars, (row_has[:, None] & zone & (r_h >= thr_h)).astype(np.uint8))
    if np.any(v_bars):
        col_has = v_bars.any(axis=0)
        v_bars = np.maximum(v_bars, (col_has[None, :] & zone & (r_v >= thr_v)).astype(np.uint8))
    bars = np.maximum(h_bars, v_bars)
    bar_px = int(np.count_nonzero(bars))
    bar_frac = bar_px / float(zone_px)
    if not (0.010 <= bar_frac <= 0.38):
        return None

    # Require >=2 distinct long bar components (or a connected grid spanning >=45% width & height).
    n_cc, _, stats, _ = cv.connectedComponentsWithStats(bars)
    long_bars = 0
    for i in range(1, n_cc):
        bw, bh = int(stats[i, cv.CC_STAT_WIDTH]), int(stats[i, cv.CC_STAT_HEIGHT])
        if max(bw, bh) >= line_len:
            long_bars += 1
            if bw >= 0.45 * w and bh >= 0.45 * h:
                long_bars += 1
    if long_bars < 2:
        return None
    if float(np.median(dyn[bars > 0])) > max(20.0, 0.30 * peak_c):
        return None
    # True wire-mesh cage bars slice directly across moving animal territory (not outer room
    # borders or empty box walls far from where animals move).
    active_motion = cv.dilate((dyn > max(24.0, 0.35 * peak_c)).astype(np.uint8), disk(13)) > 0
    if float(np.mean(active_motion[bars > 0])) < 0.25:
        return None
    # Dilate by 1px to cover anti-aliased bar edges cleanly.
    return cv.dilate(bars, disk(3))


def bridge_mask_across_bars(raw_u8, bar_mask, bridge_width=9):
    """Re-weld mouse silhouettes sliced by static wire-mesh bars without inflating into open floor."""
    if bar_mask is None:
        return raw_u8
    k_b = disk(max(5, int(bridge_width) | 1))
    # Only light up bar pixels sandwiched tightly next to foreground fragments.
    dil = cv.dilate(raw_u8, k_b)
    bridged = np.maximum(raw_u8, dil & bar_mask)
    # Close tiny 1-2px gaps strictly inside `raw_u8 | bar_mask` so bridged fragments merge cleanly.
    closed = cv.morphologyEx(bridged, cv.MORPH_CLOSE, disk(5))
    return np.where((raw_u8 > 0) | (bar_mask > 0), closed, raw_u8).astype(np.uint8)


def make_area_map_fn(perspective, single_area):
    """Build fast `local_single_area(cy)` callable from fitted oblique perspective parameters."""
    if perspective is None:
        return None
    slope, intercept, h_ref = perspective
    if abs(slope) < 1e-4 or intercept <= 1e-3 or h_ref <= 1.0:
        return None
    inv_h = 1.0 / float(h_ref)
    inv_ic = 1.0 / float(intercept)
    base_a = float(single_area)

    def _area_at(cy):
        yn = float(cy) * inv_h - 0.5
        s = (intercept + slope * yn) * inv_ic
        s = 0.42 if s < 0.42 else (2.25 if s > 2.25 else s)
        return base_a * s * s

    return _area_at


def _fit_perspective_scale(cy_list, area_list, h):
    """Detect steep oblique camera tilt where near mice have >=1.28x linear scale vs far mice."""
    if len(cy_list) < 10 or h < 32:
        return None
    cy = np.asarray(cy_list, dtype=np.float64)
    sa = np.sqrt(np.maximum(np.asarray(area_list, dtype=np.float64), 1.0))
    yn = cy / float(h) - 0.5
    if float(yn.max() - yn.min()) < 0.32:
        return None

    # Robust IRLS Huber fit so occasional 2-mouse huddled blobs don't tilt the slope.
    w = np.ones_like(yn)
    slope, ic = 0.0, float(np.median(sa))
    for _ in range(4):
        w_sum = float(w.sum())
        if w_sum < 4.0:
            return None
        ym = float((w * yn).sum()) / w_sum
        sm = float((w * sa).sum()) / w_sum
        dy = yn - ym
        denom = float((w * dy * dy).sum())
        if denom < 1e-5:
            return None
        slope = float((w * dy * (sa - sm)).sum()) / denom
        ic = sm - slope * ym
        resid = np.abs(sa - (ic + slope * yn))
        mad = max(1.0, float(np.median(resid)) * 1.4826)
        w = np.minimum(1.0, (1.5 * mad) / np.maximum(resid, 1e-6))

    if ic <= 1.0:
        return None
    # Weighted correlation check ensures genuine perspective gradient rather than random noise.
    pred = ic + slope * yn
    ss_res = float((w * (sa - pred) ** 2).sum())
    sm_w = float((w * sa).sum() / w.sum())
    ss_tot = float((w * (sa - sm_w) ** 2).sum())
    if ss_tot < 1e-6:
        return None
    r2 = 1.0 - ss_res / ss_tot
    if r2 < 0.38:
        return None
    r_nf = (ic + 0.4 * slope) / max(0.5, ic - 0.4 * slope)
    if 0.78 <= r_nf <= 1.28:
        return None
    return (float(slope), float(ic), float(h))


def compute_foreground(gray_canon, bg_clean, arena_mask=None, dual=False):
    """Compute illumination-balanced foreground contrast map."""
    shifts = exposure_shifts(gray_canon)
    gain = foreground_boost(bg_clean, arena_mask=arena_mask)
    out = np.empty(gray_canon.shape, dtype=np.float32)
    for t in range(len(gray_canon)):
        out[t] = foreground_frame(gray_canon[t], bg_clean, gain, shifts[t], dual=dual)
    return out


def _hist_percentile(cdf, total, q):
    if total <= 0:
        return 0.0
    target = (total - 1) * (q / 100.0)
    idx = int(np.searchsorted(cdf, target, side="left"))
    return min(511, idx) * 0.5


def _hist_peak_contrast(frames_iter, valid_zone=None):
    """Exact 0.5-level histogram contrast estimator using 4 KB RAM instead of 100 MB float64 sort."""
    hist = np.zeros(512, dtype=np.int64)
    for fg_t in frames_iter:
        vals = fg_t[valid_zone] if valid_zone is not None else fg_t.ravel()
        if not vals.size:
            continue
        bins = np.clip((vals * 2.0 + 0.5).astype(np.int32), 0, 511)
        hist += np.bincount(bins, minlength=512)
    cdf = hist.cumsum()
    total = int(cdf[-1])
    if total == 0:
        return 0.0, 0.0
    noise = _hist_percentile(cdf, total, 75.0)
    floor_cut = max(18.0, 4.0 * noise)
    start_bin = min(511, int(np.floor(floor_cut * 2.0)) + 1)
    active_hist = hist[start_bin:]
    active_cdf = active_hist.cumsum()
    active_total = int(active_cdf[-1]) if active_cdf.size else 0
    if active_total >= 24:
        target = (active_total - 1) * 0.95
        idx = int(np.searchsorted(active_cdf, target, side="left"))
        peak = min(511, start_bin + idx) * 0.5
    else:
        peak = _hist_percentile(cdf, total, 99.6)
    return float(peak), float(noise)


def _active_peak_contrast(fg_stack, valid_zone=None):
    """Measure true mouse contrast peak independent of how small mice are in the frame."""
    return _hist_peak_contrast(fg_stack, valid_zone=valid_zone)


def _mask_solidity_aspect(comp_mask, area):
    """Fast contour convex hull + image-moment aspect ratio (20x faster than full-pixel hull/cov)."""
    contours, _ = cv.findContours(comp_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if contours:
        c_pts = contours[0] if len(contours) == 1 else np.vstack(contours)
        hull_area = float(cv.contourArea(cv.convexHull(c_pts)))
    else:
        hull_area = float(area)
    solidity = float(np.clip(area / max(float(area), hull_area), 0.0, 1.0))

    m = cv.moments(comp_mask, binaryImage=True)
    if m["m00"] > 0:
        a_m = m["m00"]
        mu20 = m["mu20"] / a_m
        mu02 = m["mu02"] / a_m
        mu11 = m["mu11"] / a_m
        tr = mu20 + mu02
        disc = float(np.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4.0 * mu11 * mu11)))
        eig1 = 0.5 * (tr + disc)
        eig0 = 0.5 * (tr - disc)
    else:
        eig1, eig0 = 1.0, 1.0
    aspect = float(np.sqrt(max(eig1, 1.0) / max(eig0, 0.5)))
    return solidity, aspect


def _compact_motion_maps(gray_sample):
    """Accumulate per-frame spatially compact foreground hits for both polarities.

    Filtering per-frame blobs BEFORE temporal union prevents thin moving cables/tethers,
    tails, or vibrating borders from sweeping out large fake motion fans.
    """
    h, w = gray_sample.shape[1:]
    shifts = exposure_shifts(gray_sample)
    p96 = _order_stat_norm(gray_sample, shifts, 96)
    p04 = _order_stat_norm(gray_sample, shifts, 4)
    dyn = p96 - p04

    peak, noise = _active_peak_contrast(dyn[None])
    if peak < 18.0:
        z = np.zeros((h, w), np.uint8)
        return z, z, dyn, peak, 0.0, 0.0, 0.0, 0.0

    thr = max(22.0, min(60.0, max(4.0 * noise, 0.28 * peak)))
    # Per-frame opening wide enough to kill 2-4 px fiber-optic cables & edge jitter
    # while preserving compact mouse bodies (>=7 px wide on working resolution).
    open_d = max(5, round(min(h, w) * 0.013)) | 1
    open_k = disk(open_d)
    min_blob = max(28, round(h * w * 0.00018))

    dark_hits = np.zeros((h, w), dtype=np.uint16)
    light_hits = np.zeros((h, w), dtype=np.uint16)
    dark_score = 0.0
    light_score = 0.0
    dark_rings, light_rings = [], []
    ring_k = disk(max(7, round(min(h, w) * 0.03)))

    step = max(1, len(gray_sample) // 24)
    for k_idx in range(0, len(gray_sample), step):
        sh = float(shifts[k_idx])
        f = gray_sample[k_idx].astype(np.float32)
        if sh:
            f -= sh
            np.clip(f, 0.0, 255.0, out=f)
        for sign, diff, hits in (
            ("dark", p96 - f, dark_hits),
            ("light", f - p04, light_hits),
        ):
            m = cv.morphologyEx((diff > thr).astype(np.uint8), cv.MORPH_OPEN, open_k)
            lab, stats = components(m)
            for i in range(1, len(stats)):
                a = int(stats[i, cv.CC_STAT_AREA])
                if a < min_blob or a > 0.45 * h * w:
                    continue
                x0, y0, bw, bh = stats[i, :4]
                sub = (lab[y0 : y0 + bh, x0 : x0 + bw] == i).astype(np.uint8)
                solidity, aspect = _mask_solidity_aspect(sub, a)
                if solidity < 0.48 or aspect > 5.0:
                    continue
                pad = max(6, open_d)
                rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
                rx1, ry1 = min(w, x0 + bw + pad), min(h, y0 + bh + pad)
                cmask = (lab[ry0:ry1, rx0:rx1] == i).astype(np.uint8)
                ring = (cv.dilate(cmask, ring_k) > 0) & (cmask == 0)
                patch = f[ry0:ry1, rx0:rx1]
                ring_diff = (
                    float(np.median(patch[ring]) - np.median(patch[cmask > 0]))
                    if ring.any()
                    else 0.0
                )
                signed_ring = ring_diff if sign == "dark" else -ring_diff
                if signed_ring < 10.0:
                    continue
                comp_contrast = float(diff[y0 : y0 + bh, x0 : x0 + bw][sub > 0].mean())
                hits[y0 : y0 + bh, x0 : x0 + bw] += sub
                contrib = solidity * signed_ring * comp_contrast * np.sqrt(min(a, 4000))
                if sign == "dark":
                    dark_score += contrib
                    dark_rings.append(signed_ring)
                else:
                    light_score += contrib
                    light_rings.append(signed_ring)

    dark_mask = (dark_hits >= 2).astype(np.uint8)
    light_mask = (light_hits >= 2).astype(np.uint8)
    d_med_ring = float(np.median(dark_rings)) if dark_rings else 0.0
    l_med_ring = float(np.median(light_rings)) if light_rings else 0.0
    return dark_mask, light_mask, dyn, peak, dark_score, light_score, d_med_ring, l_med_ring


def _detect_polarity(
    gray_sample,
    motion_mask,
    dark_score=None,
    light_score=None,
    dark_ring=0.0,
    light_ring=0.0,
    dark_mask=None,
    light_mask=None,
):
    """Decide 'dark', 'light', or 'mixed' (both dark and light mice in the same arena)."""
    if dark_score is not None and light_score is not None and (dark_score > 0 or light_score > 0):
        hi = max(dark_score, light_score)
        lo = min(dark_score, light_score)
        weak_ring = light_ring if dark_score >= light_score else dark_ring
        # Require substantial independent score, strong ring contrast (>=22), and non-overlapping
        # territory so faint specular halos next to dark mice never falsely trigger 'mixed'.
        if lo >= 0.14 * hi and weak_ring >= 22.0 and dark_mask is not None and light_mask is not None:
            d_px = int(np.count_nonzero(dark_mask))
            l_px = int(np.count_nonzero(light_mask))
            overlap = int(np.count_nonzero((dark_mask > 0) & (light_mask > 0)))
            smaller = min(d_px, l_px)
            if smaller >= 60 and overlap < 0.72 * smaller:
                return "mixed"
        return "dark" if dark_score >= light_score else "light"

    shifts = exposure_shifts(gray_sample)
    p95 = _order_stat_norm(gray_sample, shifts, 95)
    p50 = _order_stat_norm(gray_sample, shifts, 50)
    p05 = _order_stat_norm(gray_sample, shifts, 5)

    if np.count_nonzero(motion_mask) < 16:
        med = float(np.median(p50))
        dark_tail = med - float(np.percentile(p50, 1))
        light_tail = float(np.percentile(p50, 99)) - med
        return "light" if light_tail > dark_tail * 1.15 else "dark"

    m = motion_mask > 0
    skew_dark = float(np.median(p50[m] - p05[m]))
    skew_light = float(np.median(p95[m] - p50[m]))
    return "dark" if skew_dark >= skew_light else "light"


def _clean_motion_mask(gray_sample, coat_override=None):
    """Build a polarity-consistent mask of genuinely moving compact animals."""
    dark_m, light_m, dyn, peak, d_sc, l_sc, d_ring, l_ring = _compact_motion_maps(gray_sample)
    detected = (
        coat_override
        if coat_override in ("dark", "light", "mixed")
        else _detect_polarity(gray_sample, dark_m | light_m, d_sc, l_sc, d_ring, l_ring, dark_m, light_m)
    )
    if detected == "mixed":
        chosen = np.maximum(dark_m, light_m)
    elif detected == "dark":
        chosen = dark_m
    else:
        chosen = light_m

    if np.count_nonzero(chosen) >= 16:
        return chosen, dyn, peak, detected

    h, w = gray_sample.shape[1:]
    if peak < 18.0:
        return np.zeros((h, w), np.uint8), dyn, peak, detected
    shifts = exposure_shifts(gray_sample)
    _, noise = _active_peak_contrast(dyn[None])
    thr = max(22.0, min(60.0, max(4.0 * noise, 0.25 * peak)))
    cleaned = cv.morphologyEx((dyn > thr).astype(np.uint8), cv.MORPH_OPEN, disk(3))
    p50 = _order_stat_norm(gray_sample, shifts, 50)
    hits = np.zeros((h, w), dtype=np.uint16)
    cut = thr * 0.65
    for k_idx in range(len(gray_sample)):
        f = gray_sample[k_idx].astype(np.float32)
        if shifts[k_idx]:
            f -= float(shifts[k_idx])
            np.clip(f, 0.0, 255.0, out=f)
        hits += (np.abs(f - p50) > cut)
    cleaned[hits < 2] = 0
    return cleaned, dyn, peak, detected


def _grow_arena_mask(bg_bgr_or_gray, bg_canon, motion_mask, dyn):
    """Grow the arena interior from motion seeds using floor appearance and wall edges."""
    h, w = bg_canon.shape
    ys, xs = np.nonzero(motion_mask)
    if len(xs) < 16:
        return np.ones((h, w), np.uint8), (0, 0, w, h)

    mx0, my0, mx1, my1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    mw, mh = mx1 - mx0, my1 - my0
    motion_box_area = mw * mh

    # Sample floor appearance from the brighter portion of bg_canon on moving pixels.
    seed_vals = bg_canon[ys, xs]
    floor_cut = float(np.percentile(seed_vals, 35))
    clean_seed = seed_vals >= floor_cut
    sy, sx = ys[clean_seed], xs[clean_seed]
    if len(sx) < 12:
        sy, sx = ys, xs

    if bg_bgr_or_gray.ndim == 3:
        # Smooth fine granular/striped bedding texture before floor similarity growing.
        bg_sm = cv.GaussianBlur(bg_bgr_or_gray, (7, 7), 1.4)
        lab = cv.cvtColor(bg_sm, cv.COLOR_BGR2LAB).astype(np.float32)
        blur_k = max(31, (min(h, w) // 3) | 1)
        l_flat = lab[:, :, 0] - cv.GaussianBlur(lab[:, :, 0], (blur_k, blur_k), 0) + 128.0
        lab_f = np.dstack((l_flat, lab[:, :, 1], lab[:, :, 2]))
        med = np.median(lab_f[sy, sx], axis=0)
        mad = np.median(np.abs(lab_f[sy, sx] - med), axis=0)
        tol = np.array(
            [max(34.0, 5.5 * mad[0]), max(12.0, 4.5 * mad[1]), max(12.0, 4.5 * mad[2])],
            dtype=np.float32,
        )
        dist = np.sqrt(np.sum(((lab_f - med) / tol) ** 2, axis=2))
        floor_like = dist <= 1.25
    else:
        blur_k = max(31, (min(h, w) // 3) | 1)
        bg_sm = cv.GaussianBlur(bg_canon, (7, 7), 1.4)
        flat = bg_sm - cv.GaussianBlur(bg_sm, (blur_k, blur_k), 0) + 128.0
        med = float(np.median(flat[sy, sx]))
        mad = float(np.median(np.abs(flat[sy, sx] - med)))
        tol = max(34.0, 5.5 * mad)
        floor_like = np.abs(flat - med) <= tol

    # Strong static edges in smoothed bg act as arena-wall barriers (resistant to granular bedding).
    smooth_bg = cv.GaussianBlur(bg_canon, (7, 7), 1.4)
    gx = cv.Sobel(smooth_bg, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(smooth_bg, cv.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad_thr = max(22.0, float(np.percentile(grad, 88)) * 1.35)
    barrier = grad > grad_thr

    cand = (floor_like & (~barrier)).astype(np.uint8)
    cand = cv.morphologyEx(cand, cv.MORPH_OPEN, disk(5))
    cand[motion_mask > 0] = 1

    _, labels = cv.connectedComponents(cand)
    touched = np.unique(labels[motion_mask > 0])
    touched = touched[touched > 0]
    if not len(touched):
        return np.ones((h, w), np.uint8), (0, 0, w, h)

    # Keep the dominant arena region(s) by motion energy so a tiny detached blinking
    # corner timestamp cannot drag the ROI across the whole video.
    energies = {int(c): float(dyn[(labels == c) & (motion_mask > 0)].sum()) for c in touched}
    top_e = max(energies.values())
    kept = [c for c, e in energies.items() if e >= 0.15 * top_e]
    grown = np.isin(labels, kept).astype(np.uint8)
    active_motion = motion_mask & grown

    close_d = max(11, round(min(h, w) * 0.05))
    grown = cv.morphologyEx(grown, cv.MORPH_CLOSE, disk(close_d))
    padded = np.pad(grown, 1, mode="constant", constant_values=0)
    ff = padded.copy()
    cv.floodFill(ff, None, (0, 0), 2)
    grown = (ff[1:-1, 1:-1] != 2).astype(np.uint8)

    grown_area = int(np.count_nonzero(grown))
    touches_sides = (
        int(grown[0, :].any())
        + int(grown[-1, :].any())
        + int(grown[:, 0].any())
        + int(grown[:, -1].any())
    )

    if (
        grown_area > max(motion_box_area * 4.5, h * w * 0.55)
        and motion_box_area < h * w * 0.25
        and touches_sides >= 3
    ):
        pad = max(18, round(max(mw, mh) * 0.14))
        x0, y0 = max(0, mx0 - pad), max(0, my0 - pad)
        x1, y1 = min(w, mx1 + pad), min(h, my1 + pad)
        fallback = np.zeros((h, w), np.uint8)
        fallback[y0:y1, x0:x1] = 1
        return fallback, (x0, y0, x1 - x0, y1 - y0)

    eroded = cv.morphologyEx(grown, cv.MORPH_OPEN, disk(7))
    grown = np.maximum(eroded, active_motion)
    # A stationary animal touching a wall cuts a mouse-sized notch out of the
    # floor. Fill shallow concavities of an otherwise convex, bounded arena.
    if touches_sides == 0:
        contour = max(cv.findContours(grown, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0], key=cv.contourArea)
        hull = cv.convexHull(contour)
        if cv.contourArea(contour) >= 0.95 * cv.contourArea(hull):
            cv.fillConvexPoly(grown, hull, 1)
    gy_idx, gx_idx = np.nonzero(grown)
    if len(gx_idx) < 16:
        return np.ones((h, w), np.uint8), (0, 0, w, h)

    x0, y0 = int(gx_idx.min()), int(gy_idx.min())
    x1, y1 = int(gx_idx.max()) + 1, int(gy_idx.max()) + 1
    if (x1 - x0) * (y1 - y0) > 0.88 * h * w:
        return grown, (0, 0, w, h)
    return grown, (x0, y0, x1 - x0, y1 - y0)


def _safe_close(img_u8, radius):
    """Morphological closing that preserves dark arena walls touching image borders.

    Downsamples automatically when `radius` is large so wide-kernel floor repair runs in
    milliseconds even on low-power 1-vCPU servers while keeping smooth floor accuracy.
    """
    h, w = img_u8.shape
    if radius > 12 and min(h, w) >= 96:
        ds = min(max(2, int(round(radius / 9.0))), max(2, min(h, w) // 48))
        sw, sh = max(24, w // ds), max(24, h // ds)
        small = cv.resize(img_u8, (sw, sh), interpolation=cv.INTER_AREA)
        rs = max(3, int(round(radius / ds)))
        pad = rs + 2
        padded = cv.copyMakeBorder(small, pad, pad, pad, pad, cv.BORDER_REPLICATE)
        closed_s = cv.morphologyEx(padded, cv.MORPH_CLOSE, disk(2 * rs + 1))[pad:-pad, pad:-pad]
        return cv.resize(closed_s, (w, h), interpolation=cv.INTER_LINEAR).astype(np.float32)
    pad = radius + 2
    padded = cv.copyMakeBorder(img_u8, pad, pad, pad, pad, cv.BORDER_REPLICATE)
    closed = cv.morphologyEx(padded, cv.MORPH_CLOSE, disk(2 * radius + 1))
    return closed[pad:-pad, pad:-pad].astype(np.float32)


def match_scene_levels(sample, reference):
    """In place, align sampled native luma with the BGR-derived gray used during tracking.

    Both inputs begin at the same decoded frame. Only expand studio-range
    values when that reduces the error on this paired observation.
    """
    first = cv.blur(sample[0], (5, 5))
    target = cv.blur(reference, (5, 5))
    lut = np.clip((np.arange(256) - 16) * (255.0 / 219.0), 0, 255).astype(np.uint8)
    if cv.norm(cv.LUT(first, lut), target, cv.NORM_L1) < cv.norm(first, target, cv.NORM_L1):
        offset = np.median(target.astype(np.float32) - cv.LUT(first, lut))
        lut = np.clip(lut + offset, 0, 255).astype(np.uint8)
        for frame in sample:
            cv.LUT(frame, lut, dst=frame)
    return sample


def _texture_pair(frame):
    """Smoothed luminance and local high-frequency energy of bedding or grating."""
    smooth = cv.blur(frame, (5, 5))
    width = max(5, round(min(frame.shape) * 0.042)) | 1
    return smooth, cv.blur(cv.absdiff(frame, smooth).astype(np.float32), (width, width))


def _texture_candidates(smooth, detail_q, bg, texture, shifts):
    """Collect compact patches of smooth fur obscuring the usual floor texture."""
    t, h, w = smooth.shape
    cutoff = 0.63 * texture - 0.61
    blobs = []
    inv_s = np.float32(1.0 / 16.0)
    for k in range(t):
        # Require a local loss of detail above the quantisation floor.
        d_k = detail_q[k].astype(np.float32) * inv_s
        raw = ((d_k < cutoff) & (d_k < 8)).astype(np.uint8)
        raw = cv.morphologyEx(raw, cv.MORPH_OPEN, disk(5))
        raw = cv.morphologyEx(raw, cv.MORPH_CLOSE, disk(5))
        _, lab, stats, centers = cv.connectedComponentsWithStats(raw)
        for j in range(1, len(stats)):
            x, y, bw, bh, area = stats[j]
            if not max(30, 0.0012 * h * w) <= area <= 0.16 * h * w:
                continue
            if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
                continue
            sub = np.s_[y : y + bh, x : x + bw]
            mask = (lab[sub] == j).astype(np.uint8)
            solidity, aspect = _mask_solidity_aspect(mask, area)
            if solidity < 0.6 or aspect > 3.6:
                continue
            tone = cv.mean(smooth[k][sub], mask)[0] - shifts[k]
            delta = tone - cv.mean(bg[sub], mask)[0]
            blobs.append((k, area, tone, delta, *centers[j]))
    return np.asarray(blobs)


def _repair_texture_floor(bg, texture, center, span):
    """Inpaint smooth, compact patches of the learned coat colour in place."""
    h, w = bg.shape
    kernel = max(7, round(min(h, w) * 0.44))
    local = cv.blur(texture, (kernel, kernel))
    floor = cv.blur(bg, (kernel, kernel))
    holes = (texture < 0.62 * local) & (np.abs(floor - bg) > 17) & (local >= 4)
    holes &= np.abs(bg - center) > 0.25 * span
    _, lab, stats, _ = cv.connectedComponentsWithStats(holes.astype(np.uint8))
    for j in range(1, len(stats)):
        x, y, bw, bh, area = stats[j]
        if not 0.002 * h * w <= area <= 0.10 * h * w or area < 0.35 * bw * bh:
            continue
        if x < 2 or y < 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue
        region = lab == j
        texture[region] = local[region]
        bg[region] = floor[region]


def _textured_floor_mask(bg, texture, center, span, seeds):
    """Estimate the accessible floor between smooth dark walls."""
    floor = ((bg > center - 0.23 * span) & (texture >= 2.0)).astype(np.uint8)
    floor = cv.morphologyEx(floor, cv.MORPH_OPEN, disk(9))
    contours, _ = cv.findContours(floor, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv.convexHull(max(contours, key=cv.contourArea))
    region = cv.fillConvexPoly(np.zeros_like(floor), hull, 1)
    if region.mean() <= 0.27:
        return None
    region = cv.dilate(region, disk(5))
    xs, ys = seeds.astype(int).T
    if np.mean(region[ys, xs]) >= 0.9:
        return region
    # An occupied corner can truncate an otherwise rectangular floor.
    rect = cv.minAreaRect(hull)
    if cv.contourArea(hull) < 0.7 * np.prod(rect[1]):
        return None
    box = np.rint(cv.boxPoints(rect)).astype(np.int32)
    return cv.fillConvexPoly(region, box, 1)


def _texture_model(samp):
    """Find animals by the floor texture they occlude, even without a strong shadow.

    Require repeated, compact losses of detail across frames. Infer coat brightness
    from their interiors. A uniform or uninformative floor uses luminance alone.
    """
    t, h, w = samp.shape
    if t < 6 or min(h, w) < 48:
        return None
    if np.count_nonzero(_texture_pair(samp[t // 2])[1] >= 2) < 0.22 * h * w:
        return None
    smooth = np.empty_like(samp)
    detail_q = np.empty_like(samp, dtype=np.uint8)
    for j, frame in enumerate(samp):
        sm, dt = _texture_pair(frame)
        smooth[j] = sm
        np.clip(dt * 16.0, 0.0, 255.0, out=dt)
        detail_q[j] = dt.astype(np.uint8)
    texture = _order_stat(detail_q, 75).astype(np.float32) * np.float32(1.0 / 16.0)
    if np.count_nonzero(texture >= 2) < 0.40 * h * w:
        return None
    shifts = exposure_shifts(smooth)
    bg = _order_stat_norm(smooth, shifts, 50)
    patches = _texture_candidates(smooth, detail_q, bg, texture, shifts)
    if len(patches) < t * 0.6:
        return None

    # Signed contrast distinguishes independent dark and light coats. When
    # this cue is weak, require repeated motion over a sizeable distance.
    delta = patches[:, 3]
    dark = patches[delta < -10, 2]
    light = patches[delta > 10, 2]
    weak = patches[(np.abs(delta) > 4.5) & (np.abs(delta) < 24)]
    span = 0.0
    dark_max = light_min = light_support = floor_mask = None
    if len(dark) >= 0.25 * t and len(light) >= 0.5 * t:
        low, high = np.median(dark), np.median(light)
        span = float(high - low)
    # Light fur on very bright bedding can also be darker than the floor.
    # Require both tones in comparable, separate bodies on repeated frames.
    bright_floor = False
    if span <= 45:
        pairs = []
        for frame in range(t):
            bodies = patches[(patches[:, 0] == frame) & (delta < 10)]
            if len(bodies) < 2:
                continue
            first, second = bodies[np.argsort(-bodies[:, 1])[:2]]
            if second[1] < 0.3 * first[1]:
                continue
            dimmer, paler = sorted((first, second), key=lambda b: b[2])
            if paler[2] - dimmer[2] > 45 and dimmer[3] < -25:
                pairs.append((dimmer[2], paler[2]))
        if len(pairs) >= 0.3 * t:
            dark, light = np.asarray(pairs).T
            low, high = np.median(dark), np.median(light)
            span = float(high - low)
            bright_floor = True
    if span > 45:
        center = float((low + high) / 2)
        if not bright_floor:
            dark_max = float(low + np.clip(np.ptp(np.percentile(dark, [25, 75])), 8, 25))
            light_min = float(high - np.clip(np.ptp(np.percentile(light, [25, 75])), 8, 25))
            # Requiring a dimmer observation at the same location excludes
            # persistent reflections from the absolute light-coat test.
            dim = _order_stat_norm(smooth, shifts, 10)
            light_support = np.clip((high - dim) / (0.30 * span), 0, 1)
        _repair_texture_floor(bg, texture, center, span)
        floor_mask = _textured_floor_mask(bg, texture, high if bright_floor else center, span, patches[:, 4:6])
        if bright_floor:
            texture = cv.blur(texture, (11, 11))
        strong_dark = False
    elif (
        len(np.unique(weak[:, 0])) >= 0.23 * t
        and len(weak) >= 0.75 * np.count_nonzero(np.abs(delta) >= 24)
        and np.ptp(weak[:, 4:], axis=0).max() > 0.35 * max(h, w)
    ):
        # A near-isoluminant coat may be accompanied by much darker animals.
        span = 0.0
        center = float(np.median(weak[:, 2]))
        min_area = 0.5 * float(np.median(weak[:, 1]))
        strong_frames = 0
        for k in range(t):
            diff = bg - (smooth[k].astype(np.float32) - shifts[k])
            mask = cv.morphologyEx((diff > 35).astype(np.uint8), cv.MORPH_OPEN, disk(7))
            _, stats = components(mask)
            if any(
                area > min_area and x > 0 and y > 0 and x + bw < w and y + bh < h
                for x, y, bw, bh, area in stats[1:]
            ):
                strong_frames += 1
        strong_dark = strong_frames >= 0.3 * t
        if strong_dark:
            # A dark animal can briefly add edges to a smooth floor. Its
            # departure should not look like a second, low-contrast animal.
            typical = _order_stat(detail_q, 50).astype(np.float32) * np.float32(1.0 / 16.0)
            texture = np.where(texture > 1.5 * typical, typical, texture)
        patches = weak
    else:
        return None

    return dict(
        bright_floor=bright_floor,
        dark_max=dark_max,
        light_support=light_support,
        light_min=light_min,
        floor_mask=floor_mask,
        bg=bg,
        floor_detail=texture,
        center=center,
        span=span,
        strong_dark=strong_dark,
        area=float(np.percentile(patches[:, 1], 75)),
        seeds=patches[:, 4:6],
    )


def texture_foreground(frame, profile, shift=0.0, *, pair=False):
    """Combine the disappearance of floor detail with local contrast and coat tone."""
    smooth, detail = _texture_pair(frame)
    value = smooth.astype(np.float32) - shift
    texture = profile["floor_detail"]
    if not profile["bright_floor"]:
        residual = value - profile["bg"]
        drop = np.maximum((texture - detail) / (texture + 1.8), 0.0)
    shade = value - profile["center"]
    span = profile["span"]
    if profile["bright_floor"]:
        # The pale coat can match the floor luminance. Require a local
        # loss of granular detail for that class, with a gap around the
        # midpoint to prevent interpolation at the dark outline from firing.
        dark = np.clip((-shade - 0.14 * span) / 12, 0, 1)
        light = np.clip((shade - 0.09 * span) / 12, 0, 1)
        detail = cv.blur(detail, (5, 5))
        fading = np.clip((texture - detail) / 2.5, 0, 1)
        strength = np.where(shade < 0, dark, light * fading)
    elif span:
        tone = np.clip((np.abs(shade) / span - 0.085) * 5, 0, 1)
        contrast = np.clip((np.abs(residual) - 5) / (span * 0.35), 0, 1)
        strength = np.minimum(0.6 * contrast + drop, 1.0) * tone
        dark = np.clip((profile["dark_max"] + 5 - value) / 10, 0, 1) * np.clip((9 - detail) / 4, 0, 1)
        light = np.clip((value - profile["light_min"] + 5) / 10, 0, 1) * np.clip((6 - detail) / 4, 0, 1)
        light *= profile["light_support"]
        strength = np.where(shade < 0, dark, np.maximum(light, strength))
    else:
        tone = np.clip((34.0 - np.abs(shade)) / 12, 0, 1)
        contrast = np.minimum(np.abs(residual) / (20 if profile["strong_dark"] else 28), 1.0)
        low_noise = np.clip((texture + 1 - detail) / (texture + 0.5), 0, 1)
        strength = np.minimum(drop + (0.6 if profile["strong_dark"] else 0.26) * contrast * low_noise, 1.0) * tone
    # The low-contrast test requires a smooth interior even if the relative
    # texture drop is large. A high-contrast dark body needs no such test.
    strength *= np.clip((11.0 - detail) / 4.0, 0, 1)
    # Once two distinct coats have been established, a bright patch of
    # tightly curled fur can still have substantial texture. Blur before
    # accepting it so a thin bright wire cannot pass as a second animal.
    if pair and not profile["bright_floor"] and span >= 80:
        cut = max(profile["center"] + 0.27 * span, profile["light_min"] - 12)
        bright = np.clip((value - cut) / 12, 0, 1) * np.clip((23 - detail) / 6, 0, 1)
        if profile["floor_mask"] is not None:
            bright *= profile["floor_mask"]
        strength = np.maximum(strength, cv.blur(bright, (5, 5)))
    if profile["strong_dark"]:
        dark = np.clip((-residual - 15) / 30, 0, 1) * np.clip(-shade / 43, 0, 1)
        strength = np.maximum(strength, dark)
    if profile["floor_mask"] is not None:
        strength *= profile["floor_mask"]
    if profile["bright_floor"]:
        strength = cv.GaussianBlur(strength, (9, 9), 1.5)
    # Keep contact between distinguishable coats from fusing their masks.
    dark_pixels = None
    if span:
        dark_pixels = shade < 0
    elif profile["strong_dark"]:
        dark_pixels = shade < -35
    return cv.morphologyEx(strength * 100.0, cv.MORPH_CLOSE, disk(5)), dark_pixels


def detect_coat_from_gray(gray):
    """Fast in-memory coat polarity detection ('dark', 'light', or 'mixed') without re-decoding."""
    t = len(gray)
    idx = np.linspace(0, t - 1, min(t, 28), dtype=int)
    samp = gray[idx]
    model = _texture_model(samp)
    if model is not None:
        return "mixed" if model["span"] else "dark"
    _, _, _, detected = _clean_motion_mask(samp)
    return detected


def build_clean_background(
    gray_canon,
    arena_mask=None,
    repair_width=24,
    dual=False,
    *,
    quantile=96,
    pit_min_drop=None,
    max_samples=20,
):
    """Reconstruct a mouse-free floor background.

    - Single-polarity (`dual=False`, canonical dark-mouse space): high-quantile floor +
      border-preserving closing repairs compact dark pits left by stationary mice.
      When `pit_min_drop` is set (sliding-window long-video mode), only mouse-level
      dark pits are repaired so shifted bedding mounds are absorbed into the floor.
    - Mixed-coat (`dual=True`, black + white mice on neutral floor): temporal median
      gives the neutral floor unaffected by passing dark or white mice, then repairs
      both compact dark pits and bright peaks inside the arena floor.
    """
    t = len(gray_canon)
    idx = np.linspace(0, t - 1, min(t, max_samples), dtype=int)
    samp = gray_canon[idx]
    shifts = exposure_shifts(samp)
    h, w = samp.shape[1:]
    r = int(np.clip(round(repair_width * 1.9), 9, max(13, min(h, w) // 4)))

    if dual:
        bg_m = _order_stat_norm(samp, shifts, 50)
        if arena_mask is not None and arena_mask.shape == (h, w) and np.count_nonzero(arena_mask) > 64:
            mask = arena_mask > 0
            floor_med = float(np.median(bg_m[mask]))
            bg_u8 = np.clip(bg_m, 0, 255).astype(np.uint8)
            closed = _safe_close(bg_u8, r)
            opened = 255.0 - _safe_close(255 - bg_u8, r)
            drop_thr = float(pit_min_drop) if pit_min_drop is not None else 22.0
            dark_pit = mask & ((closed - bg_m) > drop_thr) & (bg_m < floor_med - drop_thr)
            light_peak = mask & ((bg_m - opened) > drop_thr) & (bg_m > floor_med + drop_thr)
            out = bg_m.copy()
            out[dark_pit] = closed[dark_pit]
            out[light_peak] = opened[light_peak]
            return out
        return bg_m

    bg_t = _order_stat_norm(samp, shifts, quantile)
    if arena_mask is not None and arena_mask.shape == bg_t.shape and np.count_nonzero(arena_mask) > 64:
        mask = arena_mask > 0
        exterior_dark = (~mask) & (bg_t < float(np.percentile(bg_t[mask], 50)) - 20.0)
        src = np.where(exterior_dark, 0.0, bg_t).astype(np.uint8)
        closed = _safe_close(src, r)
        if exterior_dark.any():
            rim = cv.dilate(exterior_dark.astype(np.uint8), disk(5)) > 0
            closed = np.where(rim, bg_t, closed)
        if pit_min_drop is not None:
            repaired = np.where(mask & ((closed - bg_t) >= float(pit_min_drop)), closed, bg_t)
            return repaired
        return np.where(mask, np.maximum(bg_t, closed), bg_t)

    closed = _safe_close(bg_t.astype(np.uint8), r)
    pit = closed - bg_t
    p04 = _order_stat_norm(samp, shifts, 4)
    dyn = bg_t - p04
    peak_d, noise_d = _active_peak_contrast(dyn[None])
    active = dyn > max(20.0, 4.0 * noise_d, 0.25 * peak_d)
    if np.count_nonzero(active) >= 16:
        floor_ref = float(np.percentile(bg_t[active], 40))
    else:
        floor_ref = float(np.percentile(bg_t, 50))

    drop_thr = float(pit_min_drop) if pit_min_drop is not None else 22.0
    pit_mask = (pit > drop_thr) & (closed >= floor_ref - 35.0)
    _, lab, stats, _ = cv.connectedComponentsWithStats(pit_mask.astype(np.uint8))
    repair = np.zeros((h, w), dtype=np.float32)
    max_pit = 0.22 * h * w
    for i in range(1, len(stats)):
        area = int(stats[i, cv.CC_STAT_AREA])
        bw, bh = int(stats[i, cv.CC_STAT_WIDTH]), int(stats[i, cv.CC_STAT_HEIGHT])
        if area < 20 or area > max_pit:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        fill_ratio = area / max(1, bw * bh)
        if aspect <= 5.0 and fill_ratio >= 0.32:
            repair[lab == i] = 1.0
    if repair.any():
        repair = cv.GaussianBlur(repair, (5, 5), 1.0)
    return bg_t + pit * np.clip(repair * 1.4, 0.0, 1.0)


def build_background_schedule(
    gray_canon,
    arena_mask=None,
    repair_width=24,
    dual=False,
    window=200,
    *,
    peak_contrast=None,
):
    """Build either a single clean background (short clips <=200f) or sliding-window keyframes.

    Adapts smoothly to disturbed bedding or gradual lighting drift over longer videos while
    still preserving stationary high-contrast mice.
    Returns (keyframe_indices, bg_list).
    """
    t = len(gray_canon)
    if t <= window:
        return np.array([0], dtype=int), [
            build_clean_background(gray_canon, arena_mask=arena_mask, repair_width=repair_width, dual=dual)
        ]
    local_win = 120
    step = 60
    centers = list(range(0, t, step))
    if centers[-1] != t - 1:
        centers.append(t - 1)
    half = local_win // 2
    pit_drop = max(40.0, 0.68 * float(peak_contrast)) if peak_contrast else None
    bgs = []
    for c in centers:
        lo = max(0, c - half)
        hi = min(t, c + half)
        if hi - lo < 40:
            lo = max(0, t - local_win)
            hi = t
        bgs.append(
            build_clean_background(
                gray_canon[lo:hi],
                arena_mask=arena_mask,
                repair_width=repair_width,
                dual=dual,
                quantile=85,
                pit_min_drop=pit_drop,
            )
        )
    return np.array(centers, dtype=int), bgs


def bg_at(frame_idx, key_indices, bgs):
    """Linearly interpolate background snapshot at frame `frame_idx`."""
    if len(bgs) == 1:
        return bgs[0]
    pos = int(np.searchsorted(key_indices, frame_idx))
    if pos <= 0:
        return bgs[0]
    if pos >= len(bgs):
        return bgs[-1]
    t0, t1 = int(key_indices[pos - 1]), int(key_indices[pos])
    if t1 == t0:
        return bgs[pos]
    alpha = (frame_idx - t0) / float(t1 - t0)
    return (1.0 - alpha) * bgs[pos - 1] + alpha * bgs[pos]


def blob_features(fg_frame, comp_mask, peak_contrast, est_area, dyn_norm, border_touch=0.0, bar_mask=None):
    """Compute a 10-D scale-invariant feature vector for one candidate foreground blob."""
    if bar_mask is not None:
        eff_mask = cv.bitwise_and(comp_mask, cv.bitwise_not(bar_mask))
        if cv.countNonZero(eff_mask) >= 9:
            ys, xs = np.nonzero(eff_mask)
        else:
            ys, xs = np.nonzero(comp_mask)
    else:
        ys, xs = np.nonzero(comp_mask)
    area = float(cv.countNonZero(comp_mask)) if bar_mask is not None else float(len(xs))
    if area < 9 or len(xs) < 4:
        return np.zeros(10, dtype=np.float32)

    vals = fg_frame[ys, xs]
    scale_c = max(25.0, float(peak_contrast))
    mean_v = float(vals.mean())
    rel_contrast = float(np.clip(mean_v / scale_c, 0.0, 1.5))
    k90 = min(len(vals) - 1, int(round(0.90 * (len(vals) - 1))))
    peak_c = float(np.clip(float(np.partition(vals, k90)[k90]) / scale_c, 0.0, 1.5))

    solidity, aspect = _mask_solidity_aspect(comp_mask, area)
    aspect_ok = float(np.clip(1.0 - max(0.0, aspect - 3.6) / 3.5, 0.0, 1.0))

    if est_area > 0:
        ratio = area / est_area
        if ratio < 1.0:
            area_fit = float(np.clip((ratio - 0.18) / 0.52, 0.0, 1.0))
        else:
            area_fit = float(np.clip(1.0 - max(0.0, np.log2(ratio) - 3.2) / 3.0, 0.2, 1.0))
    else:
        area_fit = 0.85

    k3 = disk(3)
    eroded = cv.erode(comp_mask, k3)
    dilated = cv.dilate(comp_mask, k3)
    inner_m = cv.subtract(comp_mask, eroded)
    outer_m = cv.subtract(dilated, comp_mask)
    if cv.countNonZero(inner_m) and cv.countNonZero(outer_m):
        in_mean = cv.mean(fg_frame, mask=inner_m)[0]
        out_mean = cv.mean(fg_frame, mask=outer_m)[0]
        edge_sharp = float(np.clip((in_mean - out_mean) / (0.65 * scale_c), 0.0, 1.3))
    else:
        edge_sharp = 0.5

    # Local 9px outer-ring contrast: separates crisp animal bodies from diffuse shadows/cables.
    dil_wide = cv.dilate(comp_mask, disk(9))
    outer_wm = cv.subtract(dil_wide, comp_mask)
    if cv.countNonZero(outer_wm):
        out_wm = cv.mean(fg_frame, mask=outer_wm)[0]
        ring_contrast = float(np.clip((mean_v - out_wm) / (0.85 * scale_c), 0.0, 1.5))
    else:
        ring_contrast = rel_contrast

    uniformity = float(np.clip(1.0 - float(vals.std()) / max(mean_v, 1.0), 0.0, 1.0))
    motion_support = float(np.clip(float(dyn_norm[ys, xs].mean()), 0.0, 1.0)) if dyn_norm is not None else 0.5
    # Penalize static blobs plastered along outer frame borders (walls/reflections).
    interior_score = float(np.clip(1.0 - border_touch * (1.0 - 0.7 * motion_support), 0.0, 1.0))
    return np.array(
        [
            rel_contrast,
            peak_c,
            solidity,
            aspect_ok,
            area_fit,
            edge_sharp,
            uniformity,
            motion_support,
            interior_score,
            ring_contrast,
        ],
        dtype=np.float32,
    )


def score_blob(features, weights=BLOB_WEIGHTS, bias=BLOB_BIAS):
    return float(features @ weights + bias)


def _blob_span(pts):
    """Principal-axis span and width matching pose.py's silhouette definition."""
    center = pts.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(pts.T))
    u = (pts - center) @ axes[:, 1]
    v = (pts - center) @ axes[:, 0]
    lo_u, hi_u = np.quantile(u, [0.005, 0.995])
    lo_v, hi_v = np.quantile(v, [0.02, 0.98])
    return float(max(1.0, hi_u - lo_u)), float(max(1.0, hi_v - lo_v))


def _empty_static_scene(samp, raw):
    """Check an apparently still field for empty space and flat rectangular fixtures."""
    first = samp[0]
    # Suppress isolated codec ringing while retaining even local motion.
    ref = cv.blur(first, (3, 3))
    if any(cv.norm(ref, cv.blur(frame, (3, 3)), cv.NORM_INF) > 10 for frame in samp[1:]):
        return False
    _, labels, stats, _ = cv.connectedComponentsWithStats(raw)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 16:
            continue
        # An empty box can also have a dark outline around the entire floor.
        if w > 0.8 * raw.shape[1] and h > 0.8 * raw.shape[0] and area < 0.25 * w * h:
            center = labels[y + h // 6 : y + h - h // 6, x + w // 6 : x + w - w // 6]
            if not np.any(center == i):
                continue
        # Test the unrounded outline before opening. Even a fully stationary
        # animal normally leaves curved corners or visible texture inside.
        if min(w, h) < 8 or area < 0.98 * w * h:
            return False
        interior = first[y + 2 : y + h - 2, x + 2 : x + w - 2]
        if cv.meanStdDev(interior)[1][0, 0] > 2.0:
            return False
    return True


def estimate_foreground_params(gray_canon, arena_mask=None, bgr_sample=None, dual=False, *, texture=None):
    """Estimate contrast threshold, body scale (area, length, width) and mouse count.

    Estimate the background on a bounded sample, then score one foreground
    frame at a time to avoid retaining a full-resolution foreground stack.
    """
    t, h, w = gray_canon.shape
    idx = np.linspace(0, t - 1, min(t, 20), dtype=int)
    samp = gray_canon[idx]
    shifts_s = exposure_shifts(samp)

    p96 = _order_stat_norm(samp, shifts_s, 96)
    p04 = _order_stat_norm(samp, shifts_s, 4)
    dyn = p96 - p04
    del p04

    if texture is None:
        texture = _texture_model(samp)
    elif texture is False:
        texture = None
    if texture is not None and bool(texture["span"]) != bool(dual):
        texture = None
    if texture is not None:
        # Keep the floor for segmentation and compare coat shades against
        # their learned midpoint for both identity and pose.
        bg_clean = texture["bg"]
        if texture["bright_floor"]:
            bg_clean = np.full_like(bg_clean, texture["center"])
        area = texture["area"]
        est_width = float(max(11.0, np.sqrt(area) * 0.56))
        peak_c, fg_thresh = (80.0, 28.0) if texture["strong_dark"] else (100.0, 47.5)
        valid_zone = arena_mask > 0 if arena_mask is not None else np.ones((h, w), bool)
        bar_mask = noise_floor = None
        bg_keys, bg_list = np.array([0], dtype=int), [bg_clean]

        def iter_fg_clean():
            for k_i in range(len(samp)):
                fg, dark = texture_foreground(samp[k_i], texture, shifts_s[k_i])
                if texture["bright_floor"]:
                    # Calibration must separate touching coats just like tracking.
                    edge = cv.morphologyEx(dark.view(np.uint8), cv.MORPH_GRADIENT, disk(3))
                    fg[edge > 0] = 0
                yield fg
    else:
        bg_t = _order_stat_norm(samp, shifts_s, 50) if dual else p96
        if arena_mask is None:
            motion_mask, dyn_m, _, _ = _clean_motion_mask(samp, coat_override="mixed" if dual else "dark")
            if np.count_nonzero(motion_mask) >= 16:
                bg_ref = _order_stat(bgr_sample, 50) if bgr_sample is not None else bg_t
                arena_mask, _ = _grow_arena_mask(bg_ref, bg_t, motion_mask, dyn_m)

        if arena_mask is not None and arena_mask.shape == (h, w) and np.count_nonzero(arena_mask) > 64:
            valid_zone = arena_mask > 0
        else:
            valid_zone = np.ones((h, w), dtype=bool)

        gain_rough = foreground_boost(bg_t, arena_mask=arena_mask)
        peak_c, noise_c = _hist_peak_contrast(
            (foreground_frame(samp[k], bg_t, gain_rough, shifts_s[k], dual=dual) for k in range(len(samp))),
            valid_zone=valid_zone,
        )
        fg_thresh = float(np.clip(max(24.0, 4.0 * noise_c, (0.44 if dual else 0.50) * peak_c), 22.0, 128.0))

        # Detect wire-mesh bars early so both rough width estimation and background closing
        # handle opaque bars cleanly (closing across bright bars would smear them over the floor!).
        bar_mask_early = detect_static_bars(bg_t, dyn, peak_c, arena_mask=None)
        rough_widths = []
        init_open = disk(max(3, round(min(h, w) * 0.015)))
        rough_step = max(1, len(samp) // 16)
        for k_i in range(0, len(samp), rough_step):
            frame = foreground_frame(samp[k_i], bg_t, gain_rough, shifts_s[k_i], dual=dual)
            m = ((frame > fg_thresh) & valid_zone).astype(np.uint8)
            if bar_mask_early is not None:
                m = bridge_mask_across_bars(m, bar_mask_early, bridge_width=9)
            m = cv.morphologyEx(m, cv.MORPH_OPEN, init_open)
            lab, stats = components(m)
            if len(stats) <= 1:
                continue
            areas = stats[1:, cv.CC_STAT_AREA]
            min_a = max(25, int(0.15 * np.max(areas)))
            for i in range(1, len(stats)):
                a = int(stats[i, cv.CC_STAT_AREA])
                if a < min_a or a > 0.35 * h * w:
                    continue
                x, y, bw, bh = stats[i, :4]
                mask = (lab[y : y + bh, x : x + bw] == i).view(np.uint8)
                pts = cv.findNonZero(mask).reshape(-1, 2) + np.int32([x, y])
                _, width = _blob_span(pts.astype(np.float32))
                rough_widths.append(width)

        est_width = float(np.median(rough_widths)) if rough_widths else max(12.0, min(h, w) * 0.08)
        est_width = float(np.clip(est_width, 8.0, min(h, w) * 0.35))

        if bar_mask_early is not None:
            # Never morphologically close across bright wire-mesh bars (would smear bar brightness
            # across the whole floor). Use temporal high-quantile `bg_t` directly!
            bg_keys, bg_list = np.array([0], dtype=int), [bg_t]
        else:
            bg_keys, bg_list = build_background_schedule(
                gray_canon, arena_mask=arena_mask, repair_width=est_width, dual=dual, peak_contrast=peak_c
            )
        bg_clean = bg_list[0]
        gain_single = foreground_boost(bg_clean, arena_mask=arena_mask) if len(bg_list) == 1 else None

        # Textured / shimmering bedding guard: activate ONLY when the MEDIAN floor pixel
        # shimmers (iqr_p50 >= 6.5), so moving mice on clean floors never trigger it!
        noise_floor = None
        if len(samp) >= 6:
            p80 = _order_stat_norm(samp, shifts_s, 80)
            p20 = _order_stat_norm(samp, shifts_s, 20)
            bg_iqr = p80 - p20
            iqr_p50 = float(np.percentile(bg_iqr[valid_zone], 50)) if valid_zone.any() else 0.0
            if iqr_p50 >= 6.5:
                noise_floor = np.where(
                    (bg_iqr > 6.5) & (bg_iqr < 0.35 * max(peak_c, 25.0)) & (dyn < 0.55 * max(peak_c, 25.0)),
                    1.5 * (bg_iqr - 5.5),
                    0.0,
                ).astype(np.float32)

        # Automatic wire-mesh cage lid / static occluding bar detection (None on clean arenas).
        bar_mask = detect_static_bars(bg_clean, dyn, peak_c, arena_mask=arena_mask)
        if bar_mask is None:
            bar_mask = bar_mask_early
        if bar_mask is not None:
            valid_zone = valid_zone | (bar_mask > 0)

        def iter_fg_clean():
            for k_i, t_i in enumerate(idx):
                if gain_single is not None:
                    yield foreground_frame(samp[k_i], bg_clean, gain_single, shifts_s[k_i], dual=dual, noise_floor=noise_floor)
                else:
                    bg_i = bg_at(int(t_i), bg_keys, bg_list)
                    g_i = foreground_boost(bg_i, arena_mask=arena_mask)
                    yield foreground_frame(samp[k_i], bg_i, g_i, shifts_s[k_i], dual=dual, noise_floor=noise_floor)

        peak_c2, noise_c2 = _hist_peak_contrast(iter_fg_clean(), valid_zone=valid_zone)
        peak_c = max(peak_c, peak_c2)
        fg_thresh = float(np.clip(max(24.0, 4.0 * noise_c2, (0.44 if dual else 0.50) * peak_c), 22.0, 128.0))

    open_w = (int(np.clip(round(0.50 * est_width), 3, max(5, min(h, w) // 8))) | 1) if est_width >= 11 else 3
    if texture is not None and texture["strong_dark"]:
        open_w = max(5, int(np.sqrt(texture["area"]) * 0.24) | 1)
    open_k = disk(open_w)
    dyn_norm = np.clip(dyn / max(30.0, peak_c * 0.6), 0.0, 1.0)

    if texture is None:
        min_raw_area = max(16, round(0.12 * est_width * est_width))
    else:
        # When the floor is brighter than both coats, small gaps in the
        # bedding are common. Count only patches close to the learned scale.
        ratio = 0.65 if texture["bright_floor"] else 0.28
        min_raw_area = max(16, round(ratio * texture["area"]))
    frame_blobs = []
    strip_frames = set()
    all_areas, all_lengths, all_widths = [], [], []
    persp_cy, persp_area = [], []

    for frame in iter_fg_clean():
        m = ((frame > fg_thresh) & valid_zone).astype(np.uint8)
        if not frame_blobs and len(samp) >= 6 and dyn.max() <= 16 and _empty_static_scene(samp, m):
            raise ValueError("No mice detected in the scene. Check arena, coat or video quality.")
        if bar_mask is not None:
            m = bridge_mask_across_bars(m, bar_mask, bridge_width=max(9, min(13, open_w + 4)))
        m = cv.morphologyEx(m, cv.MORPH_OPEN, open_k)
        lab, stats = components(m)
        blobs = []
        for i in range(1, len(stats)):
            a = int(stats[i, cv.CC_STAT_AREA])
            if a < min_raw_area or a > 0.65 * h * w:
                continue
            x0, y0, bw, bh = stats[i, :4]
            bt = float(x0 <= 1 or y0 <= 1 or x0 + bw >= w - 1 or y0 + bh >= h - 1)
            near_edge = bt > 0.0 or x0 <= 8 or y0 <= 8 or x0 + bw >= w - 8 or y0 + bh >= h - 8
            # Ignore giant border-entering intruders (human hand/arm/lid) during mouse scale/count estimation.
            if near_edge and a > 0.16 * h * w:
                continue
            pad = 5
            rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
            rx1, ry1 = min(w, x0 + bw + pad), min(h, y0 + bh + pad)
            sub_mask = (lab[ry0:ry1, rx0:rx1] == i).astype(np.uint8)
            sub_bar = bar_mask[ry0:ry1, rx0:rx1] if bar_mask is not None else None
            feats = blob_features(
                frame[ry0:ry1, rx0:rx1],
                sub_mask,
                peak_c,
                0.0,
                dyn_norm[ry0:ry1, rx0:rx1],
                border_touch=bt,
                bar_mask=sub_bar,
            )
            sc = score_blob(feats)
            if sc < -0.15:
                continue
            pts = cv.findNonZero(sub_mask).reshape(-1, 2).astype(np.float32)
            length, width = _blob_span(pts)
            aspect = length / max(1.0, width)
            # Repeated fixed, narrow strips often come from cage hardware.
            # Preserve the observation, but lower confidence in the count.
            if aspect > 3.8 and feats[7] < 0.15:
                strip_frames.add(len(frame_blobs))
            cy_b = float(y0) + 0.5 * float(bh)
            blobs.append((float(a), length, width, aspect, sc, cy_b))
            all_areas.append(float(a))
            if 1.15 <= aspect <= 3.8:
                all_lengths.append(length)
                all_widths.append(width)
                if sc >= 0.0 and bt == 0.0:
                    persp_cy.append(cy_b)
                    persp_area.append(float(a))
        frame_blobs.append(blobs)

    if not all_areas:
        return dict(
            texture=texture,
            bg=bg_clean,
            bg_keys=bg_keys,
            bg_list=bg_list,
            arena_mask=arena_mask,
            fg_thresh=fg_thresh,
            peak_contrast=peak_c,
            open_width=open_w,
            single_area=max(80.0, est_width * est_width * 1.3),
            body_length=float(np.clip(est_width * 1.65, 14.0, min(h, w) * 0.6)),
            body_width=est_width,
            count=1,
            dyn_norm=dyn_norm,
            noise_floor=noise_floor,
            bar_mask=bar_mask,
            perspective=None,
        )

    counts_per_frame = np.array([len(b) for b in frame_blobs], dtype=int)
    top_k = max(1, int(np.percentile(counts_per_frame, 85)))
    spread_areas = [b[0] for bs in frame_blobs if len(bs) >= top_k for b in bs]
    spread_lengths = [
        b[1] for bs in frame_blobs if len(bs) >= top_k for b in bs if 1.15 <= b[3] <= 3.8
    ]
    spread_widths = [
        b[2] for bs in frame_blobs if len(bs) >= top_k for b in bs if 1.15 <= b[3] <= 3.8
    ]

    # Automatic oblique-perspective scale field detection (None on standard top-down cameras).
    perspective = None if texture is not None else _fit_perspective_scale(persp_cy, persp_area, h)
    if perspective is not None:
        # Normalize areas to vertical midpoint before estimating canonical single_area!
        slope_p, ic_p, h_p = perspective
        norm_areas = []
        for bs in frame_blobs:
            if len(bs) < top_k:
                continue
            for b in bs:
                s_loc = np.clip((ic_p + slope_p * (b[5] / h_p - 0.5)) / ic_p, 0.42, 2.25)
                norm_areas.append(b[0] / (s_loc * s_loc))
        ref_areas = np.array(norm_areas if len(norm_areas) >= 3 else (spread_areas or all_areas), dtype=np.float32)
    else:
        ref_areas = np.array(spread_areas if len(spread_areas) >= 3 else all_areas, dtype=np.float32)

    if texture is None:
        a0 = _primary_single_area(ref_areas)
    else:
        # Dark-on-bright silhouettes are more complete than faint coats.
        quantile = 68 if texture["strong_dark"] else 50
        a0 = float(np.percentile(all_areas, quantile))
    # A small secondary mode among separated animals can be body fragments.
    # Keep a light opening for them and calibrate scale on whole bodies.
    fragmented = texture is None and a0 < 0.55 * np.median(ref_areas)
    if fragmented:
        a0 = float(np.median(ref_areas))
    area_map_fn = make_area_map_fn(perspective, a0)
    single_lengths = [
        b[1]
        for bs in frame_blobs
        for b in bs
        if 0.55 * (area_map_fn(b[5]) if area_map_fn else a0) <= b[0] <= 1.55 * (area_map_fn(b[5]) if area_map_fn else a0)
        and 1.1 <= b[3] <= 3.8
    ]
    single_widths = [
        b[2]
        for bs in frame_blobs
        for b in bs
        if 0.55 * (area_map_fn(b[5]) if area_map_fn else a0) <= b[0] <= 1.55 * (area_map_fn(b[5]) if area_map_fn else a0)
        and 1.1 <= b[3] <= 3.8
    ]
    body_length = float(
        np.median(single_lengths or spread_lengths or all_lengths or [np.sqrt(a0) * 1.6])
    )
    body_width = float(
        np.median(single_widths or spread_widths or all_widths or [np.sqrt(a0) * 0.95])
    )
    body_length = float(np.clip(body_length, 10.0, min(h, w) * 0.75))
    body_width = float(np.clip(body_width, 5.0, body_length))

    open_w = (int(np.clip(round(0.50 * body_width), 3, max(5, min(h, w) // 8))) | 1) if body_width >= 11 else 3
    if fragmented:
        open_w = max(3, round(0.35 * body_width) | 1)
    elif perspective is not None:
        # Keep opening kernel lean enough for far-end smaller mice under oblique perspective.
        open_w = max(3, int(round(open_w * 0.72)) | 1)
    if texture is None:
        count = _estimate_mouse_count(frame_blobs, a0, area_map_fn=area_map_fn)
    else:
        # Different coat contrasts can yield very different visible areas
        # for equally sized animals. Count repeated separated components.
        open_w = open_k.shape[0]
        partial = texture["strong_dark"] or texture["bright_floor"]
        size_cut = 0.32 * np.percentile(all_areas, 75) if partial else 0
        visible = [sum(b[0] >= size_cut for b in blobs) for blobs in frame_blobs]
        count = max(1, int(np.percentile(visible, 75)))
    # A count prior needs several fully separated observations and a stable
    # total body area through contact. Avoid overriding a second estimate
    # when shifted bedding or moving clutter changes the apparent mass.
    total = np.array([sum(b[0] for b in blobs) for blobs in frame_blobs])
    direct = counts_per_frame == count
    # A claimed count needs that many substantial, separate components.
    # Use the upper tail so occasional unambiguous separations still count.
    supported_area = None
    if count > 1 and texture is None:
        last_areas = [
            sorted((b[0] for b in row), reverse=True)[count - 1]
            for row in frame_blobs
            if len(row) >= count
        ]
        if last_areas:
            supported_area = float(np.percentile(last_areas, 90))
    consistent = np.abs(total / a0 - count) <= max(0.6, 0.2 * count)
    reliable = (
        direct.mean() >= 0.3 and consistent.mean() >= 0.8 and counts_per_frame.max() <= count
        and len(strip_frames) < 0.5 * len(frame_blobs)
    )
    return dict(
        reliable_count=int(count) if reliable else None,
        supported_area=supported_area,
        texture=texture,
        bg=bg_clean,
        bg_keys=bg_keys,
        bg_list=bg_list,
        arena_mask=arena_mask,
        fg_thresh=fg_thresh,
        peak_contrast=peak_c,
        open_width=open_w,
        single_area=float(a0),
        body_length=body_length,
        body_width=body_width,
        count=int(count),
        dyn_norm=dyn_norm,
        noise_floor=noise_floor,
        bar_mask=bar_mask,
        perspective=perspective,
    )


def _primary_single_area(areas):
    """Find the primary single-mouse area mode even when some blobs are multi-mouse huddles."""
    a = np.sort(np.asarray(areas, dtype=np.float32))
    if len(a) <= 2:
        return float(np.median(a))
    # If separated-frame blob areas fall within natural single-mouse sibling variation (<=2.35x spread),
    # use the median directly so a larger sibling isn't split into 2 mice.
    if len(a) >= 4 and float(np.percentile(a, 90)) / max(1.0, float(np.percentile(a, 10))) <= 2.35:
        return float(np.median(a))
    la = np.log2(np.maximum(a, 1.0))
    grid = np.linspace(la.min(), la.max(), 120)
    density = np.exp(-0.5 * ((grid[:, None] - la[None, :]) / 0.25) ** 2).sum(axis=1)
    peak_d = density.max()
    peaks = [
        i
        for i in range(1, len(grid) - 1)
        if density[i] >= density[i - 1] and density[i] >= density[i + 1] and density[i] >= 0.30 * peak_d
    ]
    if not peaks:
        return float(np.median(a))
    main_idx = int(np.argmax(density))
    main_area = 2.0 ** grid[main_idx]
    chosen = main_idx
    # Only drop to a smaller sub-mode when it is a true ~1/2-huddle submultiple (<=0.54x main),
    # NOT when two solo sibling mice naturally differ by 30-60% in body size!
    for p in peaks:
        cand = 2.0 ** grid[p]
        if 0.36 * main_area <= cand <= 0.54 * main_area:
            chosen = p
            break
    mode_a = 2.0 ** grid[chosen]
    near = a[(a >= 0.58 * mode_a) & (a <= 1.55 * mode_a)]
    return float(np.median(near)) if len(near) else float(mode_a)


def _estimate_mouse_count(frame_blobs, single_area, area_map_fn=None):
    """Robustly infer total mouse count across sampled frames, accounting for huddles & oblique tilt."""
    if single_area <= 0:
        return 1
    area_totals = []
    blob_sums = []
    sep_counts = []
    for blobs in frame_blobs:
        ratios = []
        for b in blobs:
            loc_a = area_map_fn(b[5]) if (area_map_fn is not None and len(b) >= 6) else single_area
            if b[0] >= 0.40 * loc_a:
                ratios.append(b[0] / max(loc_a, 1.0))
        if not ratios:
            continue
        sep_counts.append(len(ratios))
        area_totals.append(sum(ratios))
        blob_sums.append(sum(max(1, int(round(r))) for r in ratios))

    if not area_totals:
        return 1

    est_area = float(np.median(area_totals))
    est_sum = float(np.median(blob_sums))
    high_sep = int(np.percentile(sep_counts, 88))
    area_count = int(round(0.5 * est_area + 0.5 * est_sum))
    # Never pull area_count down to high_sep when mice stay huddled (high_sep <= true N).
    # Require both absolute and relative area agreement so a single mouse + occasional shadow
    # (est_area=1.0, high_sep=2) never gets miscounted as 2.
    if high_sep > area_count and est_area >= max(high_sep - 1.1, 0.72 * high_sep):
        return max(1, high_sep)
    return max(1, area_count)


def _compact_excursions(smooth, shifts, bg, tone, threshold, peak, light, fine=False):
    """Measure the area, ring contrast and extent of compact motion in each frame."""
    _, h, w = smooth.shape
    min_area = max(18, 0.0003 * h * w) if fine else max(36, 0.0008 * h * w)
    opening = disk(5 if fine else 7)
    observations = []
    hits = np.zeros_like(smooth[0])
    for frame, shift in zip(smooth, shifts, strict=True):
        level = frame.astype(np.float32) - shift
        if light:
            level = 255 - level
        mask = ((bg - level > threshold) & (level < tone)).astype(np.uint8)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, disk(5))
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, opening)
        lab, stats = components(mask)
        blobs = []
        for j in range(1, len(stats)):
            x, y, bw, bh, area = stats[j]
            if area < min_area:
                continue
            sub = np.s_[max(0, y - 8) : y + bh + 8, max(0, x - 8) : x + bw + 8]
            body = (lab[sub] == j).view(np.uint8)
            solidity, aspect = _mask_solidity_aspect(body, area)
            if solidity < 0.58 or aspect > 4:
                continue
            ring = cv.dilate(body, disk(13)) - body
            contrast = cv.mean(level[sub], ring)[0] - cv.mean(level[sub], body)[0]
            if contrast < 0.15 * peak:
                continue
            hits[sub] += body
            blobs.append((int(area), contrast, max(bw, bh)))
        observations.append(blobs)
    return observations, hits


def _motion_consensus(samp, *, full_span=False, coat=None):
    """Cross-check ambiguous counts against compact moving silhouettes.

    Use signed excursions from the observed floor before any spatial repair.
    A rigid fixture can appear permanently dark in the repaired image but
    cannot generate a trail of contrast changes across multiple body areas.
    """
    t, h, w = samp.shape
    if t < 8 or min(h, w) < 24:
        return None
    smooth = np.empty_like(samp)
    for frame, dst in zip(samp, smooth, strict=True):
        cv.blur(frame, (5, 5), dst=dst)
    shifts = exposure_shifts(smooth)
    high = _order_stat_norm(smooth, shifts, 95)
    low = _order_stat_norm(smooth, shifts, 5)
    delta = high - low
    changes = delta > max(12, np.percentile(delta, 99.4) * 0.38)
    n_changes = cv.countNonZero(changes.view(np.uint8))
    # An animal whose entire path occupies little space can be narrower
    # than the default opening. Scale the minimum area along with width.
    fine = full_span and n_changes < 0.015 * h * w
    if n_changes < 60:
        return None
    peak = float(np.percentile(delta[changes], 85))
    tone_mid = float(np.median((high[changes] + low[changes]) / 2))
    threshold = max(12, min(55, peak * 0.3))
    hypotheses = []
    for light in (False, True):
        bg = 255 - low if light else high
        tone = 255 - tone_mid if light else tone_mid
        observations, hits = _compact_excursions(smooth, shifts, bg, tone, threshold, peak, light, fine)
        # Discard tails and small fragments relative to the typical largest
        # body. Require a recurring count, stable sizes and meaningful travel.
        scale = float(np.median([max((b[0] for b in row), default=0) for row in observations]))
        if not scale:
            continue
        core = [[b for b in row if b[0] >= 0.45 * scale] for row in observations]
        visible = np.array([len(bs) for bs in core])
        count = int(np.median(visible))
        if not count or np.mean(visible == count) < 0.70:
            continue
        # A huddle can dominate the scale estimate for the whole clip. A
        # second persistent component even half its diameter is evidence
        # against replacing the original count with the smaller one.
        broad = [sum(b[0] >= 0.25 * scale for b in row) for row in observations]
        if np.mean(np.asarray(broad) > count) >= 0.70:
            continue
        areas = [b[0] for bs in core for b in bs]
        # Under flicker, exposed floor left behind by a dark body can
        # resemble a bright animal. Require a stable size distribution
        # before reversing the independently measured coat polarity.
        polarity = "light" if light else "dark"
        consistent = full_span and coat == polarity
        lo, hi = np.percentile(areas, [25, 75] if consistent else [10, 90])
        travel = 2.5 if consistent and np.all(visible == count) else 3.0
        if hi > 2.4 * lo or np.count_nonzero(hits) < travel * scale * count:
            continue
        strength = float(np.median([sum(b[0] * b[1] for b in bs) for bs in core]))
        length = float(np.median([b[2] for bs in core for b in bs]))
        # Dark walls and static cup interiors cannot reveal this learned
        # contrast. Never mask a large fraction of actual moving bodies.
        floor = bg > tone + 0.25 * threshold
        mask = cv.morphologyEx(floor.view(np.uint8), cv.MORPH_CLOSE, disk(7))
        if (hits * mask).sum() < 0.9 * hits.sum():
            if full_span:
                # Restore observed motion without opening up static fixtures.
                mask = (floor | (hits > 0)).view(np.uint8)
            else:
                mask.fill(1)
        hypotheses.append(
            dict(
                strength=strength,
                observations=observations,
                hits=hits,
                area=scale,
                count=count,
                body_length=length,
                fg_thresh=threshold,
                coat=polarity,
                arena_mask=mask,
            )
        )
    if not hypotheses:
        return None
    hypotheses.sort(key=lambda p: -p["strength"])
    if len(hypotheses) > 1 and hypotheses[1]["strength"] > 0.65 * hypotheses[0]["strength"]:
        return None
    return hypotheses[0]


def _separated_count(motion):
    """Validate brief separations using the total visible area through contact."""
    visible, totals = [], []
    for row in motion["observations"]:
        # A merged body can dominate the temporal median. Compare to the
        # largest component in this frame to retain both halves on separation.
        limit = 0.4 * max((b[0] for b in row), default=0)
        areas = [b[0] for b in row if b[0] >= limit]
        visible.append(len(areas))
        totals.append(sum(areas))
    frequent = np.flatnonzero(np.bincount(visible) >= 0.2 * len(visible))
    if len(frequent) and frequent[-1] > motion["count"]:
        count = int(frequent[-1])
        totals = np.asarray(totals)
        expected = np.median(totals[np.asarray(visible) == count])
        if np.mean(np.abs(totals - expected) <= 0.3 * expected) >= 0.8:
            return count
    return motion["count"]


def _undersized_components(params, motion):
    """Check support for the count at the scale of a measured moving body."""
    if params["count"] < motion["count"]:
        return False
    if params["count"] == motion["count"]:
        area = params["single_area"]
    else:
        area = params.get("supported_area")
    return area is not None and area < 0.45 * motion["area"]


def inspect_scene(video, roi=None, coat=None, return_mask=False, short=False, include_preview=False):
    """Fast end-to-end scene inspection with automatic stabilization and mixed-coat support."""
    frames_gray, frames_bgr, fps, (W, H), scale, duration = _sample_video_full(
        video, short=short, need_bgr=include_preview
    )

    # Auto-stabilize sampled frames when handheld camera tremor/drift is present.
    frames_gray, _, transforms_s, valid_fov, is_stab, _ = stabilize_video_frames(
        frames_gray, None
    )
    if is_stab and transforms_s is not None and frames_bgr is not None and len(frames_bgr):
        b_idx = np.linspace(0, len(transforms_s) - 1, len(frames_bgr), dtype=int)
        warped_bgr = np.empty_like(frames_bgr)
        hb, wb = frames_bgr.shape[1:3]
        for j, ti in enumerate(b_idx):
            warped_bgr[j] = cv.warpAffine(frames_bgr[j], transforms_s[ti], (wb, hb), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        frames_bgr = warped_bgr
    denoise_if_noisy(frames_gray)

    preview_b64 = None
    if include_preview and frames_bgr is not None:
        _, jpg = cv.imencode(".jpg", frames_bgr[0], [cv.IMWRITE_JPEG_QUALITY, 84])
        preview_b64 = base64.b64encode(jpg).decode("ascii")

    # A supplied crop limits both the texture and luminance measurements.
    if roi is not None:
        rx, ry, rw, rh = map(int, roi)
        sx0, sy0 = max(0, round(rx * scale)), max(0, round(ry * scale))
        sx1 = min(frames_gray.shape[2], round((rx + rw) * scale))
        sy1 = min(frames_gray.shape[1], round((ry + rh) * scale))
        frames_gray = frames_gray[:, sy0:sy1, sx0:sx1]
        if not frames_gray.size:
            raise ValueError("crop")
        if frames_bgr is not None:
            frames_bgr = frames_bgr[:, sy0:sy1, sx0:sx1]
        if is_stab:
            valid_fov = valid_fov[sy0:sy1, sx0:sx1]
    else:
        rx, ry, rw, rh = 0, 0, W, H

    profile = _texture_model(frames_gray)
    if profile is not None:
        polarity = "mixed" if profile["span"] else "dark"
        if coat in ("mixed", "dark", "light") and coat != polarity:
            profile = None
    bedding_model = None
    if profile is not None and profile["span"] and not is_stab and roi is None:
        import bedding
        bedding_model = bedding.calibrate(frames_gray)
    if bedding_model is not None:
        detected_coat = "mixed"
        (region, _, _, cut), groups = bedding_model
        count = sum(n for n, _ in groups)
        params = dict(
            reliable_count=count, count=count,
            body_length=1.8 * np.sqrt(np.median([a for _, a in groups])),
            fg_thresh=cut, peak_contrast=255, arena_mask=region,
        )
    elif profile is not None:
        detected_coat = polarity
        mask = valid_fov.copy() if is_stab else np.ones_like(frames_gray[0])
        if not profile["span"] and not profile["strong_dark"]:
            # Limit faint texture matches to the observed travel range plus
            # room for an animal to turn, excluding distant moving equipment.
            coords = profile["seeds"]
            q1, q3 = np.percentile(coords, [25, 75], axis=0)
            center = np.median(coords, axis=0)
            extent = np.maximum(1.5 * (q3 - q1), 3 * np.sqrt(profile["area"]))
            left, top = np.maximum(0, center - extent).astype(int)
            right, bottom = np.ceil(center + extent).astype(int)
            mask[:top] = mask[bottom:] = 0
            mask[:, :left] = mask[:, right:] = 0
        params = estimate_foreground_params(frames_gray, mask, dual=bool(profile["span"]), texture=profile)
    else:
        motion_mask, dyn, _, detected_coat = _clean_motion_mask(frames_gray, coat_override=coat)
        dual = detected_coat == "mixed"
        canonical = (255 - frames_gray) if detected_coat == "light" else frames_gray
        if roi is not None:
            params = estimate_foreground_params(canonical, bgr_sample=frames_bgr, dual=dual)
        else:
            if is_stab:
                motion_mask &= valid_fov
            bg = _order_stat_norm(canonical, exposure_shifts(canonical), 50 if dual else 96)
            bg_ref = _order_stat(frames_bgr, 50) if frames_bgr is not None else bg
            mask, (ax, ay, aw, ah) = _grow_arena_mask(bg_ref, bg, motion_mask, dyn)
            if is_stab:
                mask &= valid_fov
            crop = np.s_[ay : ay + ah, ax : ax + aw]
            params = estimate_foreground_params(canonical[:, crop[0], crop[1]], mask[crop], dual=dual)
            rx, ry = round(ax / scale), round(ay / scale)
            rw = min(W, max(48, min(W, round((ax + aw) / scale)) - rx))
            rh = min(H, max(48, min(H, round((ay + ah) / scale)) - ry))
            rx, ry = min(rx, W - rw), min(ry, H - rh)

    # Merged pairs can halve the component count. In that range look for
    # independent scale evidence before reducing a count. A stationary body
    # can support the original estimate even without contributing motion.
    recovery = None
    pair_limit = 2
    # Closing across narrow corridors can lift most of the background,
    # leaving the detection threshold at the peak animal contrast.
    saturated = params["fg_thresh"] > max(24.0, 0.9 * params["peak_contrast"])
    # At low frame rates a crop based on repeated hits can contain only the
    # resting site. Require a persistent body core and a separate excursion.
    narrow = profile is None and fps <= 2 and params["count"] == 1 and rw * rh < W * H / 4
    ambiguous = not params.get("reliable_count") and (saturated or params["count"] >= pair_limit)
    # A sample of just the beginning cannot rule out extra animals or
    # parts of the arena visited only later in a long recording.
    full_span = fps > 2 and (short or round(duration * fps) <= _MAX_SCAN)
    verify_area = profile is None and full_span and (params["count"] > 1 or not params.get("reliable_count"))
    if roi is None and coat is None and not is_stab and (narrow or ambiguous or verify_area):
        motion = _motion_consensus(frames_gray, full_span=full_span, coat=detected_coat)
        if motion is not None and narrow and motion["count"] == 1 and motion["coat"] == detected_coat:
            hits = motion["hits"]
            total = hits.sum()
            area = total / len(frames_gray)
            resting = np.count_nonzero(hits >= 0.5 * len(frames_gray)) >= 0.5 * area
            if resting and total - hits[crop].sum() >= 0.5 * area:
                rx, ry, rw, rh = 0, 0, W, H
                params = dict(motion, reliable_count=1)
        elif motion is not None and (
            (ambiguous and params["count"] > pair_limit * motion["count"])
            or (verify_area and _undersized_components(params, motion))
            or (saturated and params["count"] == motion["count"])
        ):
            count = motion["count"]
            if full_span and params["count"] > count:
                count = _separated_count(motion)
            if count > motion["count"] and count == params["count"] and motion["coat"] == detected_coat:
                params["reliable_count"] = count
            else:
                rx, ry, rw, rh = 0, 0, W, H
                detected_coat = motion["coat"]
                recovery = 255 - frames_gray if detected_coat == "light" else frames_gray
                params = dict(motion, count=count)
        elif motion is not None and motion["coat"] == detected_coat and motion["count"] == params["count"]:
            # Preserve an independently confirmed count when resizing would
            # split floor texture into small false silhouettes.
            params["reliable_count"] = params["count"]

    out = dict(
        roi=[rx, ry, rw, rh],
        coat=detected_coat,
        count=int(params["count"]),
        length=float(np.clip(round(params["body_length"] / scale, 1), 8.0, 300.0)),
        fg_thresh=round(float(params["fg_thresh"]), 1),
        fps=fps,
        duration=round(duration, 2),
        size=[W, H],
        auto_roi=roi is None,
        stabilized=bool(is_stab),
    )
    if preview_b64 is not None:
        out["preview"] = preview_b64
    if return_mask:
        out["_has_texture"] = bool(profile is not None)
        if params["arena_mask"] is not None:
            out["arena_mask"] = params["arena_mask"]
        if bedding_model is not None:
            out["_bedding"] = bedding_model
            out["_reliable_count"] = params["count"]
        elif recovery is not None:
            out["_scene_gray"] = recovery
            out["_reliable_count"] = params["count"]
        elif profile is not None and not is_stab:
            out["_scene_gray"] = frames_gray
        elif roi is None:
            out["_reliable_count"] = params.get("reliable_count")
    return out
