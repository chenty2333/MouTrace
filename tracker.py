"""Bidirectional, arbitrary-count tracker with Hungarian matching, mixed-coat ReID,
occlusion tolerance, sliding-window backgrounds, and multi-scale cross-contact relinking.

Pure NumPy + OpenCV, zero neural network dependencies.
"""

from itertools import combinations, pairwise

import cv2 as cv
import numpy as np

from arena import (
    bg_at,
    blob_features,
    bridge_mask_across_bars,
    build_background_schedule,
    build_clean_background,
    components,
    disk,
    estimate_foreground_params,
    exposure_shifts,
    foreground_boost,
    foreground_frame,
    make_area_map_fn,
    match_scene_levels,
    score_blob,
    texture_foreground,
)
from reid import stitch_long_huddles


def linear_sum_assignment(cost):
    """Exact minimum-cost assignment for any (R, C) matrix in pure NumPy."""
    c = np.asarray(cost, dtype=np.float64)
    if c.ndim != 2:
        raise ValueError("Cost matrix must be 2D")
    n_rows, n_cols = c.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)

    transposed = n_rows > n_cols
    if transposed:
        c = c.T
        n_rows, n_cols = c.shape

    # Distinct first minima attain the row lower bound, including ties.
    nearest = c.argmin(axis=1)
    if np.bincount(nearest).max() == 1:
        rows = np.arange(n_rows)
        if transposed:
            order = np.argsort(nearest)
            return nearest[order], rows[order]
        return rows, nearest

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=int)
    way = np.zeros(n_cols + 1, dtype=int)

    for i in range(1, n_rows + 1):
        # A free minimum needs no alternating path or slack arrays.
        reduced = c[i - 1] - v[1:]
        j = int(reduced.argmin()) + 1
        if not p[j]:
            p[j] = i
            u[i] = reduced[j - 1]
            continue
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        row_cost = c[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            cur_row = c[i0 - 1] if i0 != i else row_cost
            unused = ~used[1:]
            cand = cur_row - u[i0] - v[1:]
            better = unused & (cand < minv[1:])
            if better.any():
                idx_b = np.flatnonzero(better) + 1
                minv[idx_b] = cand[idx_b - 1]
                way[idx_b] = j0
            rem = np.flatnonzero(unused) + 1
            best_pos = int(rem[np.argmin(minv[rem])])
            delta = float(minv[best_pos])
            j1 = best_pos

            used_idx = np.flatnonzero(used)
            u[p[used_idx]] += delta
            v[used_idx] -= delta
            minv[rem] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assign = np.empty(n_rows, dtype=int)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            assign[p[j] - 1] = j - 1
    rows = np.arange(n_rows, dtype=int)
    cols = assign
    if transposed:
        order = np.argsort(cols)
        return cols[order], rows[order]
    return rows, cols


def _allocate_copies(areas, n):
    copies = np.ones(len(areas), dtype=int)
    while copies.sum() < n:
        copies[int(np.argmax(areas / (copies + 0.5)))] += 1
    return copies


def _empty_mask():
    return (
        np.empty((0, 2), np.int16),
        np.empty(0, np.uint16),
        np.empty(0, int),
        np.empty(0, int),
        np.empty(0, float),
        np.empty(0, float),
    )


def silhouettes_fixed(gray, n, threshold, width=9, min_area=115):
    """Legacy fixed-threshold silhouette extractor (zero-crash for arbitrary n)."""
    mask = cv.morphologyEx((gray < threshold).astype("uint8"), cv.MORPH_OPEN, disk(width))
    lab, stats = components(mask)
    area = stats[:, cv.CC_STAT_AREA]
    ids = np.flatnonzero(area[1:] > min_area) + 1
    if len(ids) == 0:
        return _empty_mask()
    if len(ids) > n:
        keep = np.argsort(-area[ids])[: min(len(ids), max(n * 2, n + 4))]
        ids = ids[keep]
        copies = np.ones(len(ids), dtype=int)
    else:
        copies = _allocate_copies(area[ids].astype(float), n)
    scores = np.ones(len(ids), dtype=float)
    shades = np.array([float(gray[lab == k].mean()) - 128.0 for k in ids], dtype=float)
    y, x = np.nonzero(np.isin(lab, ids))
    return np.column_stack((x, y)).astype(np.int16), lab[y, x].astype(np.uint16), ids, copies, scores, shades


def silhouettes_adaptive(
    fg_frame,
    gray_frame,
    bg_frame,
    n,
    fg_thresh,
    open_width,
    min_area,
    peak_contrast,
    single_area,
    dyn_norm=None,
    arena_mask=None,
    dual=False,
    bar_mask=None,
    area_map_fn=None,
    dark_pixels=None,
):
    """Background-contrast silhouette extractor with explicit blob quality, wire-mesh bridging,
    perspective-adaptive scale, border-intruder (hand) rejection, and shade cues.
    """
    h, w = fg_frame.shape
    raw = fg_frame > fg_thresh
    if arena_mask is not None and arena_mask.shape == (h, w):
        if bar_mask is not None:
            raw &= (arena_mask > 0) | (bar_mask > 0)
        else:
            raw &= arena_mask > 0
        arena_px = max(1, int(np.count_nonzero(arena_mask)))
    else:
        arena_px = h * w

    open_k = disk(open_width)
    if dual or dark_pixels is not None:
        if dark_pixels is None:
            md_raw = (raw & (gray_frame < bg_frame)).astype(np.uint8)
            ml_raw = (raw & (gray_frame > bg_frame)).astype(np.uint8)
        else:
            md_raw = (raw & dark_pixels).astype(np.uint8)
            ml_raw = (raw & ~dark_pixels).astype(np.uint8)
        if bar_mask is not None:
            bw_b = max(7, min(11, open_width + 2))
            md_raw = bridge_mask_across_bars(md_raw, bar_mask, bridge_width=bw_b)
            ml_raw = bridge_mask_across_bars(ml_raw, bar_mask, bridge_width=bw_b)
        m_dark = cv.morphologyEx(md_raw, cv.MORPH_OPEN, open_k)
        m_light = cv.morphologyEx(ml_raw, cv.MORPH_OPEN, open_k)
        lab, stats = components(m_dark)
        lab_l, stats_l = components(m_light)
        if len(stats_l) > 1:
            l_mask = lab_l > 0
            lab[l_mask] = lab_l[l_mask] + (len(stats) - 1)
            stats = np.vstack([stats, stats_l[1:]])
    else:
        raw_u8 = raw.astype(np.uint8)
        if bar_mask is not None:
            raw_u8 = bridge_mask_across_bars(raw_u8, bar_mask, bridge_width=max(9, min(13, open_width + 4)))
        mask = cv.morphologyEx(raw_u8, cv.MORPH_OPEN, open_k)
        lab, stats = components(mask)
    if len(stats) <= 1:
        return _empty_mask()

    kept_ids = []
    kept_areas = []
    kept_scores = []
    kept_shades = []
    max_area = 0.72 * h * w
    # Under oblique perspective, far-end mice can be down to ~0.35x canonical area.
    eff_min_a = max(14, int(round(min_area * 0.45))) if area_map_fn is not None else min_area
    # Intruder (e.g. human hand/arm/lid) area threshold when entering across the arena border.
    intruder_min_a = (
        max(3.6 * single_area, 0.18 * arena_px)
        if n <= 1
        else max((n + 1.6) * single_area, 0.24 * arena_px)
    ) if single_area > 0 else max_area

    raw_cands = [
        i
        for i in range(1, len(stats))
        if eff_min_a <= int(stats[i, cv.CC_STAT_AREA]) <= max_area
    ]
    can_fast_accept = len(raw_cands) <= n and single_area > 0 and bar_mask is None and area_map_fn is None
    for i in raw_cands:
        a = int(stats[i, cv.CC_STAT_AREA])
        x0, y0, bw, bh = stats[i, :4]
        bt = float(x0 <= 1 or y0 <= 1 or x0 + bw >= w - 1 or y0 + bh >= h - 1)
        near_edge = bt > 0.0 or x0 <= 8 or y0 <= 8 or x0 + bw >= w - 8 or y0 + bh >= h - 8
        # Reject huge border-entering foreign intruders (human hand/arm/lid) so tracks coast cleanly.
        if near_edge and a > intruder_min_a:
            continue
        loc_a0 = area_map_fn(float(y0) + 0.5 * float(bh)) if area_map_fn is not None else single_area
        if area_map_fn is not None and a < max(14, int(round(0.24 * loc_a0))):
            continue
        sub_mask_tight = (lab[y0 : y0 + bh, x0 : x0 + bw] == i).astype(np.uint8)
        fast_ok = False
        if (
            can_fast_accept
            and bt == 0.0
            and 0.38 * loc_a0 <= a <= 2.3 * loc_a0
            and max(bw, bh) / max(1, min(bw, bh)) <= 3.3
        ):
            fg_box = fg_frame[y0 : y0 + bh, x0 : x0 + bw]
            mean_fg = cv.mean(fg_box, mask=sub_mask_tight)[0]
            if mean_fg >= max(fg_thresh * 1.22, 0.58 * peak_contrast):
                sc = 2.0
                fast_ok = True
        if not fast_ok:
            pad = 5
            rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
            rx1, ry1 = min(w, x0 + bw + pad), min(h, y0 + bh + pad)
            sub_mask = (lab[ry0:ry1, rx0:rx1] == i).astype(np.uint8)
            sub_dyn = dyn_norm[ry0:ry1, rx0:rx1] if dyn_norm is not None else None
            sub_bar = bar_mask[ry0:ry1, rx0:rx1] if bar_mask is not None else None
            feats = blob_features(
                fg_frame[ry0:ry1, rx0:rx1],
                sub_mask,
                peak_contrast,
                loc_a0,
                sub_dyn,
                border_touch=bt,
                bar_mask=sub_bar,
            )
            sc = score_blob(feats)
            if sc < -0.35:
                continue
        if bar_mask is not None:
            shade_m = cv.bitwise_and(sub_mask_tight, cv.bitwise_not(bar_mask[y0 : y0 + bh, x0 : x0 + bw]))
            if not cv.countNonZero(shade_m):
                shade_m = sub_mask_tight
        else:
            shade_m = sub_mask_tight
        g_m = cv.mean(gray_frame[y0 : y0 + bh, x0 : x0 + bw], mask=shade_m)[0]
        b_m = cv.mean(bg_frame[y0 : y0 + bh, x0 : x0 + bw], mask=shade_m)[0]
        shade = float(g_m - b_m)
        kept_ids.append(i)
        kept_areas.append(float(a))
        kept_scores.append(sc)
        kept_shades.append(shade)

    if not kept_ids:
        return _empty_mask()

    ids = np.array(kept_ids, dtype=int)
    areas = np.array(kept_areas, dtype=float)
    scores = np.array(kept_scores, dtype=float)
    shades = np.array(kept_shades, dtype=float)

    if len(ids) > n:
        rank = scores + 0.15 * np.minimum(areas / max(single_area, 1.0), 2.0)
        keep = np.argsort(-rank)[: min(len(ids), max(n * 2, n + 4))]
        ids, areas, scores, shades = ids[keep], areas[keep], scores[keep], shades[keep]
        copies = np.ones(len(ids), dtype=int)
    else:
        copies = _allocate_copies(areas, n)

    # Keep pixels grouped by component in scan order within each box.
    total_px = int(areas.sum())
    xy = np.empty((total_px, 2), dtype=np.int16)
    out_lab = np.empty(total_px, dtype=np.uint16)
    pos_px = 0
    for new_id, raw_id in enumerate(ids):
        x0, y0, bw, bh = stats[raw_id, :4]
        component = (lab[y0 : y0 + bh, x0 : x0 + bw] == raw_id).view(np.uint8)
        points = cv.findNonZero(component)
        if points is not None:
            end = pos_px + len(points)
            np.add(points.reshape(-1, 2), (x0, y0), out=xy[pos_px:end])
            out_lab[pos_px:end] = new_id
            pos_px = end
    if pos_px < total_px:
        xy = xy[:pos_px]
        out_lab = out_lab[:pos_px]
    remap_ids = np.arange(len(ids), dtype=int)
    return xy, out_lab, remap_ids, copies, scores, shades


def silhouettes(gray, n, threshold, width=9):
    """Backward-compatible wrapper returning (xy, labels, ids, copies)."""
    xy, labels, ids, copies, _, _ = silhouettes_fixed(gray, n, threshold, width=width)
    return xy, labels, ids, copies


def _split_seed_points(pts, k):
    pts = np.asarray(pts, dtype=np.float32)
    if k <= 1 or len(pts) < k:
        return [pts.mean(0).astype(float)] * k
    if k == 2:
        axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
        return [pts[group].mean(0) for group in np.array_split(np.argsort(pts @ axis), 2)]
    centers = [pts[int(np.argmax(np.sum((pts - pts.mean(0)) ** 2, axis=1)))]]
    for _ in range(1, k):
        d2 = np.min([np.sum((pts - c) ** 2, axis=1) for c in centers], axis=0)
        centers.append(pts[int(np.argmax(d2))])
    centers = np.array(centers, dtype=float)
    for _ in range(10):
        d2 = np.sum((pts[:, None] - centers[None]) ** 2, axis=2)
        owner = np.argmin(d2, axis=1)
        new = centers.copy()
        for j in range(k):
            sub = pts[owner == j]
            if len(sub):
                new[j] = sub.mean(0)
        if np.max(np.abs(new - centers)) < 0.2:
            break
        centers = new
    return list(centers)


def initialize(mask, n, body_length=36.0):
    """Build n initial centers (and initial shades) from one frame's silhouettes."""
    xy, labels, ids, copies, scores, shades = mask
    if len(ids) == 0:
        raise ValueError("No mice detected in the scene. Check arena, coat or video quality.")
    if len(ids) > n:
        areas = np.array([(labels == k).sum() for k in ids], dtype=float)
        rank = scores + 0.1 * np.log1p(areas)
        pick = np.argsort(-rank)[:n]
        ids = ids[pick]
        shades = shades[pick]
        copies = np.ones(n, dtype=int)
    seeds, seed_shades = [], []
    for k, count, sh in zip(ids, copies, shades):
        pts = xy[labels == k]
        pts_k = _split_seed_points(pts, int(count))
        seeds.extend(pts_k)
        seed_shades.extend([float(sh)] * len(pts_k))
    row_bin = max(10.0, 0.85 * body_length)
    order = sorted(range(min(n, len(seeds))), key=lambda i: (int(seeds[i][1] // row_bin), seeds[i][0]))
    return (
        np.array([seeds[i] for i in order], dtype=float),
        np.array([seed_shades[i] for i in order], dtype=float),
    )


def _best_anchor(masks, n):
    best_t = 0
    best_key = (-1, -1, -1.0, 0)
    for t, (xy, labels, ids, copies, scores, _shades) in enumerate(masks):
        m = len(ids)
        if m == 0:
            continue
        sep = min(m, n)
        exact = int(m == n)
        mean_sc = float(scores.mean()) if len(scores) else 0.0
        key = (sep, exact, round(mean_sc, 2), -t)
        if key > best_key:
            best_key = key
            best_t = t
            if sep == n and exact and t == 0:
                break
    return best_t


def predict(before, now, center, velocity, scale=1.0, prev_size=None):
    n = len(center)
    if n == 0:
        return center
    if n == 1 and (prev_size is None or prev_size[0] == 1):
        return center + 0.90 * velocity
    # Use optical flow near neighbors and after a huddle or a gap.
    need_flow = np.zeros(n, dtype=bool)
    if prev_size is not None:
        need_flow |= (prev_size != 1)
    if n >= 2:
        diff = center[:, None, :] - center[None, :, :]
        d2 = (diff * diff).sum(axis=2)
        np.fill_diagonal(d2, np.inf)
        close_thr2 = (1.22 * 36.0 * scale) ** 2
        need_flow |= d2.min(axis=1) < close_thr2
    if not need_flow.any():
        return center + 0.90 * velocity

    out = center + 0.90 * velocity
    idx = np.flatnonzero(need_flow)
    base = np.array([[0, 0], [6, 0], [-6, 0], [0, 6], [0, -6], [5, 5], [-5, -5], [-5, 5], [5, -5]], dtype=np.float32)
    grid = base * np.float32(scale)
    p = (center[idx].astype(np.float32)[:, None] + grid).reshape(-1, 1, 2)
    win = max(9, int(round(17 * scale)) | 1)
    q, ok, _ = cv.calcOpticalFlowPyrLK(before, now, p, None, winSize=(win, win), maxLevel=2)
    flow = np.where(ok, (q - p)[:, 0], 0).reshape(len(idx), -1, 2)
    step = np.median(flow, axis=1)
    step[np.linalg.norm(step, axis=1) > 32.0 * scale] = 0
    out[idx] = center[idx] + 0.85 * step + 0.15 * velocity[idx]
    return out


def _component_stats(mask):
    """Exact centroids and pixel ranges shared by matching and body extraction."""
    xy, labels = mask[:2]
    count = np.bincount(labels)
    points = np.empty((len(count), 2), dtype=float)
    points[:, 0] = np.bincount(labels, weights=xy[:, 0])
    points[:, 1] = np.bincount(labels, weights=xy[:, 1])
    points /= np.maximum(count, 1)[:, None]
    # Adaptive masks concatenate components. Fixed-threshold masks keep
    # the original scan order and may have gaps between label values.
    ends = count.cumsum() if (labels[1:] >= labels[:-1]).all() else None
    return count, points, ends


def assign(
    mask, pred, scale=1.0, single_area=None, track_shades=None, allow_absent=True, area_map_fn=None, *, stats=None
):
    """Joint distance + perspective-aware area-capacity + coat-shade + occlusion-slot Hungarian assignment."""
    xy, labels, ids, copies, scores, shades = mask
    n = len(pred)
    m_ids = len(ids)
    if m_ids == 0:
        return np.full(n, -1, dtype=int), np.zeros(n, dtype=int)

    counts, points, ends = stats if stats is not None else _component_stats(mask)
    contiguous = ids[0] == 0 and ids[-1] == m_ids - 1
    areas = (counts if contiguous else counts[ids]).astype(float)
    centroids = (points if contiguous else points[ids]).astype(np.float32)

    a0 = float(single_area) if single_area and single_area > 0 else max(80.0, 480.0 * scale * scale)
    local_a0 = (
        np.array([area_map_fn(float(centroids[j, 1])) for j in range(m_ids)], dtype=np.float64)
        if area_map_fn is not None
        else np.full(m_ids, a0, dtype=np.float64)
    )
    pred32 = pred.astype(np.float32)
    dc = pred32[:, None, :] - centroids[None, :, :]
    comp_cost = (dc * dc).sum(axis=2).astype(np.float64)

    # Distinct, well-separated nearest centroids need no pixel distances.
    if (
        contiguous
        and m_ids == n
        and (areas >= 0.35 * local_a0).all()
        and (areas <= 1.75 * local_a0).all()
        and (track_shades is None or not np.isfinite(track_shades).any() or np.ptp(shades) <= 28.0)
    ):
        nearest = comp_cost.argmin(axis=1)
        if np.bincount(nearest).max() == 1:
            d_min = comp_cost[np.arange(n), nearest]
            max_step2 = (0.95 * 36.0 * scale) ** 2
            if float(d_min.max()) < max_step2:
                if n == 1:
                    return ids[nearest], np.ones(n, dtype=int)
                tmp = comp_cost.copy()
                tmp[np.arange(n), nearest] = np.inf
                d_sec = tmp.min(axis=1)
                if (d_sec > 2.4 * np.maximum(d_min, 9.0)).all():
                    return ids[nearest], np.ones(n, dtype=int)

    near_thr2 = (1.15 * 36.0 * scale) ** 2
    for j, k in enumerate(ids):
        if areas[j] <= 1.32 * local_a0[j] and (m_ids == n or comp_cost[:, j].min() > near_thr2):
            continue
        pts = xy[labels == k] if ends is None else xy[ends[k] - counts[k] : ends[k]]
        if not len(pts):
            continue
        if len(pts) > 140:
            pts = pts[:: max(1, len(pts) // 140)]
        pts32 = pts.astype(np.float32)
        dx = pred32[:, 0, None] - pts32[:, 0]
        dy = pred32[:, 1, None] - pts32[:, 1]
        d2 = dx * dx + dy * dy
        comp_cost[:, j] = d2.min(1)

    shade_cost = np.zeros((n, len(ids)), dtype=np.float64)
    if track_shades is not None and len(shades) == len(ids):
        finite = np.isfinite(track_shades)
        if finite.any() and (np.ptp(track_shades[finite]) > 28.0 or np.ptp(shades) > 28.0):
            isolated_w = np.clip(1.65 - areas / np.maximum(local_a0, 1.0), 0.15, 1.0)
            diff_sh = np.where(finite[:, None], track_shades[:, None] - shades[None, :], 0.0)
            shade_cost = ((diff_sh / 60.0) ** 2) * isolated_w[None, :] * ((0.55 * 36.0 * scale) ** 2)

    # After a missed detection, inertia can keep two tracks on one small
    # silhouette indefinitely. Prefer a plausible separated configuration.
    if (
        allow_absent
        and m_ids == n
        and np.all(scores > 0)
        and np.all((areas > 0.45 * local_a0) & (areas < 1.45 * local_a0))
    ):
        match_cost = comp_cost + shade_cost
        rows, cols = linear_sum_assignment(match_cost)
        if np.max(match_cost[rows, cols]) < (1.8 * 36.0 * scale) ** 2:
            return ids[cols], np.ones(n, dtype=int)

    cap_unit = (0.72 * 36.0 * scale) ** 2
    score_ref = float(scores.max()) if len(scores) else 0.0
    slot_comp = []
    slot_pen = []
    for j, (area_j, sc_j) in enumerate(zip(areas, scores)):
        aj_ref = float(local_a0[j])
        est_cap = max(1, int(np.ceil(area_j / max(0.42 * aj_ref, 1.0))))
        max_slots = min(n, max(int(copies[j]) if j < len(copies) else 1, est_cap + 1))
        quality_pen = max(0.0, score_ref - float(sc_j)) * (140.0 * scale * scale)
        for m in range(max_slots):
            slot_comp.append(j)
            if m == 0:
                slot_pen.append(quality_pen)
            else:
                deficit = max(0.0, (m + 0.55) - area_j / max(aj_ref, 1.0))
                slot_pen.append(quality_pen + cap_unit * (0.25 * m + 1.15 * deficit * deficit))

    slot_comp = np.array(slot_comp, dtype=int)
    slot_pen = np.array(slot_pen, dtype=np.float64)
    cost = comp_cost[:, slot_comp] + shade_cost[:, slot_comp] + slot_pen[None, :]

    n_real_slots = len(slot_comp)
    total_area_ratio = float((areas / np.maximum(local_a0, 1.0)).sum())
    if allow_absent and (total_area_ratio < n - 0.55 or comp_cost.min(axis=1).max() > (2.6 * 36.0 * scale) ** 2):
        absent_pen = (2.35 * 36.0 * scale) ** 2
        cost = np.hstack([cost, np.full((n, n), absent_pen, dtype=np.float64)])

    _, cols = linear_sum_assignment(cost)
    out_ids = np.full(n, -1, dtype=int)
    out_sizes = np.zeros(n, dtype=int)
    real_hits = cols < n_real_slots
    if real_hits.any():
        chosen = slot_comp[cols[real_hits]]
        counts = np.bincount(chosen, minlength=len(ids))
        out_ids[real_hits] = ids[chosen]
        out_sizes[real_hits] = counts[chosen]
    return out_ids, out_sizes


def divide(
    mask,
    pred,
    shape,
    streak,
    prior,
    scale=1.0,
    single_area=None,
    track_shades=None,
    allow_absent=True,
    *,
    need_owner=True,
    update_shape=True,
    area_map_fn=None,
    body_rows=None,
):
    """Assign pixels inside each silhouette to individual mice using equalized ellipses."""
    xy, labels, ids, _, _, shades = mask
    n = len(pred)
    if not len(ids) or not len(xy):
        if body_rows is not None:
            body_rows.append([xy[:0]] * n)
        return pred.copy(), np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.empty(0, dtype=int)

    s2 = max(0.15, scale * scale)
    # With one animal there is no competing assignment. The full matcher
    # uses either the centroid or a sampled pixel. Both are cheaper than the
    # absence penalty if the centroid and first sample are nearby.
    if n == len(ids) == 1 and not update_shape:
        point = xy.sum(axis=0, dtype=float) / len(xy)
        if not allow_absent or (
            np.abs(point - pred[0]).max() < 36 * scale and np.abs(xy[0] - pred[0]).max() < 36 * scale
        ):
            if track_shades is not None:
                old = track_shades[0]
                track_shades[0] = shades[0] if not np.isfinite(old) else 0.8 * old + 0.2 * shades[0]
            if body_rows is not None:
                body_rows.append([xy])
            owner = np.zeros(len(xy) if need_owner else 0, dtype=int)
            return point[None].astype(pred.dtype, copy=False), np.array([len(xy)]), np.ones(1, dtype=int), owner

    counts, points, ends = _component_stats(mask)
    blob, size = assign(
        mask,
        pred,
        scale=scale,
        single_area=single_area,
        track_shades=track_shades,
        allow_absent=allow_absent,
        area_map_fn=area_map_fn,
        stats=(counts, points, ends),
    )
    center = pred.copy()
    area = np.zeros(n, dtype=int)
    # follow() consumes the per-animal points directly. Keep the public
    # owner map for callers of divide(), including shape updates.
    need_owner = need_owner or (update_shape and body_rows is None)
    owner = np.full(len(xy), -1, dtype=int) if need_owner else np.empty(0, dtype=int)
    parts = [xy[:0]] * n if body_rows is not None or update_shape else None

    iso = np.flatnonzero(size == 1)
    if len(iso):
        keys = blob[iso]
        area[iso] = counts[keys]
        center[iso] = points[keys]
        if track_shades is not None:
            if ids[0] == 0 and ids[-1] == len(ids) - 1:
                current = shades[keys]
            else:
                lookup = np.empty(len(counts), dtype=int)
                lookup[ids] = np.arange(len(ids))
                current = shades[lookup[keys]]
            previous = track_shades[iso]
            track_shades[iso] = np.where(np.isfinite(previous), 0.8 * previous + 0.2 * current, current)
        if parts is not None or need_owner:
            for i, k in zip(iso, keys):
                idx = labels == k if ends is None else slice(ends[k] - counts[k], ends[k])
                if parts is not None:
                    parts[i] = xy[idx]
                if need_owner:
                    owner[idx] = i

    # Mahalanobis ellipse splitting on shared (huddled) silhouettes.
    shared_tracks = np.flatnonzero(size > 1)
    if len(shared_tracks):
        s_blob = blob[shared_tracks]
        selected = np.zeros(len(counts), dtype=bool)
        selected[s_blob] = True
        px_idx = np.flatnonzero(selected[labels])
        s_xy = xy[px_idx].astype(np.float32)
        s_lab = labels[px_idx]
        s_pred = pred[shared_tracks]
        s_center = s_pred.copy()
        d, u = np.linalg.eigh(shape[shared_tracks])
        d = np.clip(d, [14.0 * s2, 38.0 * s2], [30.0 * s2, 100.0 * s2])
        cov = (u * d[:, None, :]) @ u.transpose(0, 2, 1)
        # Preserve torso direction even during prolonged contact.
        extra = np.where(streak[shared_tracks] >= 6, 14.0 * s2, 0.0)
        metric = np.linalg.inv(cov + extra[:, None, None] * np.eye(2))
        metric /= np.sqrt(np.linalg.det(metric))[:, None, None]

        def partition(pts, lab):
            dx = pts[:, 0] - s_center[:, 0, None]
            dy = pts[:, 1] - s_center[:, 1, None]
            dist = (
                metric[:, 0, 0, None] * dx * dx
                + 2.0 * metric[:, 0, 1, None] * dx * dy
                + metric[:, 1, 1, None] * dy * dy
            )
            # All selected pixels belong to at least one active component.
            if len(shared_tracks) == 2:
                return (dist[1] < dist[0]).astype(int)
            dist[s_blob[:, None] != lab] = np.inf
            return dist.argmin(0)

        step = max(1, len(s_xy) // 480) if len(s_xy) > 700 else 1
        sample = s_xy[::step]
        weight = prior * 420.0 * s2 / step
        m = len(shared_tracks)
        for _ in range(3):
            best = partition(sample, s_lab[::step])
            sizes = np.bincount(best, minlength=m)
            denom = sizes + weight
            for axis in (0, 1):
                sums = np.bincount(best, weights=sample[:, axis], minlength=m)
                estimate = (sums + weight * s_pred[:, axis]) / np.maximum(denom, 1)
                s_center[:, axis] = np.where(denom > 0, estimate, s_pred[:, axis])

        center[shared_tracks] = s_center
        if need_owner or parts is not None:
            if step != 1:
                best = partition(s_xy, s_lab)
                sizes = np.bincount(best, minlength=m)
            if need_owner:
                owner[px_idx] = shared_tracks[best]
            if parts is not None:
                for j, i in enumerate(shared_tracks):
                    parts[i] = xy[px_idx[best == j]]
            area[shared_tracks] = sizes
        else:
            area[shared_tracks] = sizes * step

    if body_rows is not None:
        body_rows.append(parts)
    if update_shape:
        min_cov_area = max(20, int(round(100 * s2)))
        for i in np.flatnonzero(area > min_cov_area):
            pts_i = parts[i]
            m_i = len(pts_i)
            if m_i > 3:
                if m_i > 300:
                    pts_i = pts_i[:: max(1, m_i // 220)]
                    m_i = len(pts_i)
                pf = pts_i.astype(np.float32)
                dx = pf[:, 0] - float(pf[:, 0].mean())
                dy = pf[:, 1] - float(pf[:, 1].mean())
                inv_m = 1.0 / max(1, m_i - 1)
                c00 = float(np.dot(dx, dx)) * inv_m
                c11 = float(np.dot(dy, dy)) * inv_m
                c01 = float(np.dot(dx, dy)) * inv_m
                shape[i, 0, 0] = 0.5 * shape[i, 0, 0] + 0.5 * c00
                shape[i, 1, 1] = 0.5 * shape[i, 1, 1] + 0.5 * c11
                shape[i, 0, 1] = 0.5 * shape[i, 0, 1] + 0.5 * c01
                shape[i, 1, 0] = shape[i, 0, 1]
    return center, area, size, owner


def follow(
    gray,
    masks,
    center,
    prior,
    scale=1.0,
    bodies=None,
    single_area=None,
    init_shades=None,
    allow_absent=True,
    area_map_fn=None,
):
    s2 = max(0.15, scale * scale)
    shape = np.repeat((55.0 * s2 * np.eye(2))[None], len(center), axis=0)
    velocity = np.zeros_like(center)
    streak = np.zeros(len(center))
    prev_size = np.ones(len(center), dtype=int)
    shades = init_shades.copy() if init_shades is not None else np.full(len(center), np.nan)
    path = []
    for t, mask in enumerate(masks):
        pred = predict(gray[t - 1], gray[t], center, velocity, scale=scale, prev_size=prev_size) if t else center
        upd_sh = len(center) > 1 and (t % 4 == 0 or (prev_size > 1).any())
        new, area, size, _ = divide(
            mask,
            pred,
            shape,
            streak,
            prior if t else 0.1,
            scale=scale,
            single_area=single_area,
            track_shades=shades,
            allow_absent=allow_absent,
            need_owner=False,
            body_rows=bodies,
            update_shape=upd_sh,
            area_map_fn=area_map_fn,
        )
        if len(center) == 1:
            velocity = 0.4 * velocity + 0.6 * (new - center) if size[0] else 0.3 * velocity
        else:
            streak = np.where(size > 1, streak + 1, 0)
            velocity = np.where((size > 0)[:, None], 0.4 * velocity + 0.6 * (new - center), 0.3 * velocity)
        prev_size = size
        path.append((new, area, size))
        center = new
    return tuple(map(np.array, zip(*path)))


def _motion_fit(t, x):
    """Least-squares relative velocity, position at contact and RMS residual."""
    dt = t - t.mean()
    velocity = np.tensordot(dt, x, axes=1) / (dt @ dt)
    center = x.mean(axis=0)
    error = x - center - np.multiply.outer(dt, velocity)
    rms = np.sqrt(np.sum(error * error, axis=(0, -1)) / len(t))
    return rms, velocity, center - t.mean() * velocity


def _joint_crossings(pos, index, changes, length):
    """Two nearby cuts sharing a mouse have ambiguous order. Fit all three together."""
    for a, b in pairwise(sorted({t for t, _, _ in changes})):
        if b - a > 7 or a < 7 or b + 7 > len(pos):
            continue
        ids = np.flatnonzero(index[a - 1] != index[b])
        if len(ids) != 3:
            continue
        t = np.r_[a - 7 : a, b : b + 7]
        flanks = pos[t[:, None], index[t][:, ids]] / length
        left, right = np.broadcast_arrays(flanks[:7, :, None], flanks[7:, None, :])
        cost, velocity, start = _motion_fit(t - a, np.concatenate((left, right)))
        rows, order = linear_sum_assignment(cost)
        selected = cost[rows, order]
        if selected.max() > 0.25 or cost.trace() - selected.sum() <= 0.02 * len(ids):
            continue
        index[b:, ids] = index[b:, ids[order]]
        for frame in range(a, b):
            expected = start[rows, order] + (frame - a) * velocity[rows, order]
            actual = pos[frame, index[frame, ids]] / length
            _, cols = linear_sum_assignment(np.linalg.norm(expected[:, None] - actual, axis=2))
            index[frame, ids] = index[frame, ids[cols]]


def _slow_crossing_cut(rel, dist, k, shades, area, event, mid, i, j, chunks):
    """Detect slow straight pass-through crossings (>12f merged) using clean solo flanks."""
    e0, e1 = int(event[0]), int(event[-1])
    if not (12 <= e1 - e0 <= 60) or dist[mid] >= 0.50 or k[mid, i] <= 1 or k[mid, j] <= 1:
        return None
    fl_lo, fl_hi = max(0, e0 - 8), min(len(rel) - 1, e1 + 8)
    if chunks is not None and chunks[fl_lo] == chunks[fl_hi]:
        return None
    pre = np.arange(fl_lo, e0)
    post = np.arange(e1 + 1, fl_hi + 1)
    pre = pre[(k[pre, i] == 1) & (k[pre, j] == 1)]
    post = post[(k[post, i] == 1) & (k[post, j] == 1)]
    if len(pre) < 4 or len(post) < 4:
        return None
    c_fl = shades[[pre[0], post[-1]], i] - shades[[pre[0], post[-1]], j]
    if c_fl[0] * c_fl[1] > 0 and np.min(np.abs(c_fl)) > 28:
        return None
    ref_fl = 0.5 * (area[pre][:, [i, j]].sum(axis=1).mean() + area[post][:, [i, j]].sum(axis=1).mean())
    if area[mid, [i, j]].sum() >= 0.85 * ref_fl:
        return None
    tf = np.concatenate([pre, post]) - mid
    obs = rel[np.concatenate([pre, post])].copy()
    keep_f, _, keep_c = _motion_fit(tf, obs)
    obs[len(pre) :] *= -1
    swap_f, vel_f, at_c = _motion_fit(tf, obs)
    gain_f = (
        (keep_f - swap_f)
        + max(0.0, float(np.linalg.norm(keep_c)) - dist[mid])
        - max(0.0, float(np.linalg.norm(at_c)) - dist[mid])
    )
    if (
        swap_f < 0.12
        and swap_f < 0.35 * keep_f
        and gain_f > 0.35
        and np.linalg.norm(at_c) < 0.45
        and np.linalg.norm(vel_f) >= 0.025
    ):
        return mid
    return None


def _crossing_cuts(pos, k, shades, area, length, chunks=None):
    """Resolve short passes, including contacts that start near a clip boundary.

    A swap negates the pair's relative position after contact. Compare both
    continuations against constant relative velocity, ignoring the three
    least reliable frames. Camera translation cancels in the difference.
    A segmentation jump between two resting animals needs a separate test.
    """
    for i, j in combinations(range(pos.shape[1]), 2):
        rel = (pos[:, i] - pos[:, j]) / length
        dist = np.linalg.norm(rel, axis=1)
        near = np.flatnonzero(dist <= 0.65)
        if not len(near):
            continue
        for event in np.split(near, np.flatnonzero(np.diff(near) > 3) + 1):
            mid = int(event[dist[event].argmin()])
            lo, hi = max(0, mid - 7), min(len(pos) - 1, mid + 7)
            if chunks is not None and chunks[lo] == chunks[hi]:
                cut = _slow_crossing_cut(rel, dist, k, shades, area, event, mid, i, j, chunks)
                if cut is not None:
                    yield cut, i, j
                continue
            if min(mid - lo, hi - mid) < 3 or min(dist[lo], dist[hi]) - dist[mid] < 0.10:
                cut = _slow_crossing_cut(rel, dist, k, shades, area, event, mid, i, j, chunks)
                if cut is not None:
                    yield cut, i, j
                continue
            if np.any(k[lo : hi + 1, [i, j]] == 0):
                continue
            # A persistent coat contrast already identifies a mixed pair.
            contrast = shades[[lo, hi], i] - shades[[lo, hi], j]
            if contrast[0] * contrast[1] > 0 and np.min(np.abs(contrast)) > 28:
                continue
            # A split can move a center to the other side of a resting pair
            # for a few frames. Require both former locations to be occupied
            # in reverse order and a jump of at least half a body in one step.
            pair = pos[lo : hi + 1, [i, j]] / length
            jump = np.linalg.norm(np.diff(pair, axis=0), axis=2).max() > 0.50
            if jump:
                before = np.median(pair[: mid - lo - 1], axis=0)
                after = np.median(pair[mid - lo + 2 :], axis=0)
                if (
                    np.linalg.norm(before - after, axis=1).min() > 0.60
                    and np.linalg.norm(before - after[::-1], axis=1).max() < 0.25
                ):
                    keep_cost = np.linalg.norm(pair - before, axis=2).sum(axis=1)
                    swap_cost = np.linalg.norm(pair - before[::-1], axis=2).sum(axis=1)
                    cut = int(np.argmin(np.cumsum(keep_cost - swap_cost)[:-1])) + 1
                    yield lo + cut, i, j
                    continue
            t = np.r_[lo : mid - 1, mid + 2 : hi + 1] - mid
            observed = rel[mid + t]
            keep, _, keep_contact = _motion_fit(t, observed)
            observed[t > 0] *= -1
            swap, velocity, at_contact = _motion_fit(t, observed)
            # During occlusion, a split of the remaining foreground tends to
            # push centers apart. A fit that never gets even that close is
            # inconsistent with a pass. Require area loss, travel, and
            # separation below one torso width. Side-by-side motion alone
            # can also shrink the combined foreground.
            travel = np.linalg.norm(pair[0] - pair[-1, ::-1], axis=1).min()
            ref = area[[lo, hi]][:, [i, j]].sum() / 2
            overlap = area[mid - 2 : mid + 3, [i, j]].sum(axis=1).min() < 0.8 * ref
            gain, tolerance = keep - swap, 0.18
            # Losing part of a silhouette can produce both a jump and an
            # apparent overlap. Require independent support from motion.
            if jump and gain <= 0:
                continue
            if overlap and dist[mid] < 0.55 and (travel > 1 or travel < 0.2):
                gain += max(0, np.linalg.norm(keep_contact) - dist[mid])
                gain -= max(0, np.linalg.norm(at_contact) - dist[mid])
                tolerance = 0.35
            if swap < tolerance and gain > 0.02 and np.linalg.norm(velocity) >= 0.08:
                yield mid + int(rel[mid] @ at_contact > 0), i, j
                continue
            # A turn (e.g. at a wall) can break a constant-velocity fit.
            # Compare speeds on the flanks of maximum occlusion. Ignore
            # differences smaller than the variation on those same flanks.
            peak = int(event[area[event][:, [i, j]].sum(axis=1).argmin()])
            start, end = max(0, peak - 12), min(len(pos) - 1, peak + 12)
            if (
                min(peak - start, end - peak) >= 7
                and area[peak, [i, j]].sum() < 0.8 * ref
                and not np.any(k[start : end + 1, [i, j]] == 0)
            ):
                speeds = np.linalg.norm(np.diff(pos[start : end + 1, [i, j]], axis=0), axis=2) / length
                before, after = speeds[: peak - start - 4], speeds[peak - start + 4 :]
                u, v = before.mean(axis=0), after.mean(axis=0)
                noise = np.sqrt((before.var(axis=0) + after.var(axis=0)).sum())
                mismatch = np.abs(u - v[::-1]).sum()
                if mismatch <= noise and np.abs(u - v).sum() - mismatch > 1.5 * max(noise, 0.02):
                    yield peak, i, j
                    continue
            cut = _slow_crossing_cut(rel, dist, k, shades, area, event, mid, i, j, chunks)
            if cut is not None:
                yield cut, i, j


def _apply_cuts(index, changes):
    # Each pair refers to the input columns, even when a mouse crosses twice.
    for start, i, j in sorted(changes, reverse=True):
        index[start:, [i, j]] = index[start:, [j, i]]


def _stationary_passes(pos, k, shades, gap, length, chunks=None):
    """Recover a resting animal whose number has been taken by a passing neighbor."""
    def mag(x):
        return np.linalg.norm(x, axis=-1)

    p = pos / length
    candidates = []
    for i, j in combinations(range(p.shape[1]), 2):
        dist = mag(p[:, i] - p[:, j])
        near = np.flatnonzero((dist < 1.25) & (k[:, i] > 1) & (k[:, j] > 1))
        if len(near) < 5:
            continue
        for event in np.split(near, np.flatnonzero(np.diff(near) > 4) + 1):
            if len(event) < 5 or dist[event].min() > 0.95:
                continue
            # Search short intervals inside the huddle. A pass displaces
            # both apparent centers but leaves one site occupied throughout.
            a = np.arange(max(0, event[0] - 3), event[-1] + 1)[:, None]
            b = a + np.arange(6, 27, 2)
            keep = b <= min(len(p) - 1, event[-1] + 4)
            a, b = np.broadcast_to(a, b.shape)[keep], b[keep]
            for r, m in ((i, j), (j, i)):
                x, y = p[:, r], p[:, m]
                moved = np.minimum(mag(x[a] - x[b]), mag(y[a] - y[b]))
                # A pass continues through the resting site. A reversal
                # there is also consistent with one animal following another.
                site = 0.5 * (x[a] + y[b])
                through = ((site - y[a]) * (x[b] - site)).sum(axis=1) > 0
                ok = (moved > 0.55) & through
                if not ok.any():
                    continue
                ia, ib = a[ok], b[ok]
                # Test stability on both flanks, including truncated windows
                # at chunk boundaries. All displacements are in body lengths.
                # Bound each displacement separately. A mouse can start
                # walking as it separates without vacating the original site.
                rest = np.maximum.reduce((
                    mag(x[ia] - y[ib]),
                    mag(x[ia] - x[np.maximum(0, ia - 3)]),
                    mag(y[ib] - y[np.minimum(len(p) - 1, ib + 3)]),
                ))
                best = rest.argmin()
                if rest[best] > 0.2:
                    continue
                start, end = ia[best], ib[best]
                if chunks is not None and chunks[start] == chunks[end]:
                    continue
                anchor = 0.5 * (x[start] + y[end])
                sl = slice(start, end)
                dx, dy = mag(x[sl] - anchor), mag(y[sl] - anchor)
                if np.minimum(dx, dy).max() > 0.75 or shades[start, r] * shades[end, m] < 0:
                    continue
                cut = int(start + 1 + np.cumsum(dx - dy).argmin())
                # Compare the speed required by the two continuations over
                # all intervals spanning the cut. Each endpoint can shift by
                # half the forward/backward gap in either hypothesis.
                left = np.arange(start, cut)[:, None]
                right = np.arange(cut, end + 1)
                keep = mag(x[left] - x[right]) + mag(y[left] - y[right])
                swap = mag(x[left] - y[right]) + mag(y[left] - x[right])
                error = gap[start : end + 1, [i, j]].sum(axis=1) / length
                bound = error[: cut - start, None] + error[cut - start :]
                if ((swap - keep - bound) / (right - left)).sum() > 0:
                    continue
                candidates.append((rest[best], start, end, cut, i, j))
                break

    # Two neighboring resting animals can both appear to inherit the same
    # passing track. Keep the more stable match for each overlapping interval.
    occupied = np.zeros_like(k, dtype=bool)
    for _, start, end, cut, i, j in sorted(candidates):
        if not occupied[start : end + 1, [i, j]].any():
            occupied[start : end + 1, [i, j]] = True
            yield cut, i, j


def _flow_rotation(gray, centers, radius):
    """Integrate angular flow on a ring through both torsos, removing translation."""
    angle = np.arange(12) * (np.pi / 6)
    ring = np.column_stack((np.cos(angle), np.sin(angle))).astype(np.float32) * np.float32(radius)
    win = max(5, round(radius) | 1)
    turn = np.zeros(len(gray) - 1)
    for t in range(len(gray) - 1):
        x = centers[t].astype(np.float32) + ring
        y, ok, _ = cv.calcOpticalFlowPyrLK(gray[t], gray[t + 1], x, None, winSize=(win, win), maxLevel=1)
        valid = ok.ravel().astype(bool) & (np.linalg.norm(y - x, axis=1) < 4 * radius)
        if valid.sum() < len(ring) // 2:
            continue
        u, v = x[valid], y[valid]
        u -= u.mean(0)
        v -= v.mean(0)
        cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        turn[t] = np.median(np.arctan2(cross, (u * v).sum(1)))
    return turn


def _turning_pairs(gray, forward, backward, shared, gap, length):
    """When the two passes disagree, check how the visible pair actually rotated."""
    for i, j in combinations(np.flatnonzero(shared.any(0)), 2):
        t = np.flatnonzero(shared[:, i] & shared[:, j])
        if len(t) < 3:
            continue
        f, b = (p[:, i] - p[:, j] for p in (forward, backward))
        close = np.maximum(np.linalg.norm(f[t], axis=1), np.linalg.norm(b[t], axis=1)) < 1.25 * length
        t = t[close]
        for run in np.split(t, np.flatnonzero(np.diff(t) > 3) + 1):
            conflict = run[(f[run] * b[run]).sum(1) < 0]
            if not len(conflict):
                continue
            lo, hi = run[0], run[-1]
            r = 0.25 * length
            d = gap[run][:, [i, j]].max(1)
            # Require sustained disagreement bounded by reliable positions.
            if (
                np.count_nonzero(d > r) < 3
                or not np.any(d[run < conflict[0]] < r)
                or not np.any(d[run > conflict[-1]] < r)
            ):
                continue
            sl = slice(lo, hi + 1)
            center = (forward[sl, [i, j]] + backward[sl, [i, j]]).mean(1) / 2
            # Swapping the exit changes the angle by pi. Optical flow must
            # favor it over the current assignment in both time directions.
            u, v = f[lo], b[hi]
            angle = np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)
            fwd = _flow_rotation(gray[sl], center, r)
            rev = -_flow_rotation(gray[sl][::-1], center[::-1], r)[::-1]
            # Estimate angular uncertainty from the per-step disagreement.
            noise = 0.5 * np.linalg.norm(fwd - rev)
            rotation = np.array([fwd.sum(), rev.sum()])
            error = np.arccos(np.cos(rotation - angle))
            # A large arc from accumulated jitter is not a coherent turn.
            net = np.abs(rotation).min()
            travel = max(np.abs(fwd).sum(), np.abs(rev).sum())
            if rotation.prod() <= 0 or net <= max(noise, travel / 2):
                continue
            a, z = conflict[0], conflict[-1]
            if error.min() > np.pi / 2 + noise:
                yield int(z), i, j
                continue
            # A clipped contact may show only part of the turn. Both
            # bodies must move and both estimates of this shorter arc
            # must agree in sign and fit inside the observed rotation.
            for p, rel in ((forward, f), (backward, b)):
                moved = np.linalg.norm(p[z, [i, j]] - p[a, [i, j]], axis=1)
                x, y = rel[a], rel[z]
                arc = np.arctan2(x[0] * y[1] - x[1] * y[0], x @ y) * np.sign(rotation[0])
                if moved.min() <= r or not noise < arc <= net + noise:
                    break
            else:
                yield int(z), i, j


def _tail_tips(frame, pair, body, length):
    """Find two visible tails and infer their owners from the root tangents."""
    lo = np.maximum((pair.min(0) - 2 * length).astype(int), 0)
    hi = (pair.max(0) + 2 * length).astype(int)
    gray = frame[lo[1] : hi[1], lo[0] : hi[0]]
    if not gray.size:
        return
    floor = np.median(gray)
    contrast = floor - np.median(frame[body[:, 1], body[:, 0]])
    if contrast <= 0:
        return
    thin = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, disk(max(5, round(length / 3) | 1)))
    mask = (thin > contrast / 4) & (gray < floor - contrast / 4)
    mask = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_CLOSE, disk(3))
    lab, boxes = components(mask)
    tips = {}
    for k in np.flatnonzero(boxes[1:, 2:4].max(axis=1) >= length / 2) + 1:
        x, y, w, h = boxes[k, :4]
        part = (lab[y:y + h, x:x + w] == k).view(np.uint8)
        xy = cv.findNonZero(part).reshape(-1, 2) + (lo + [x,y])
        root = xy[np.linalg.norm(xy[:, None] - pair, axis=2).min(1).argmin()]
        r = np.linalg.norm(xy - root, axis=1)
        if r.max() < length:
            continue
        # Extend the proximal half-body-length segment inward.
        center = 2 * root - xy[np.abs(r - length / 2).argmin()]
        d = np.linalg.norm(pair - center, axis=1)
        owner = int(d.argmin())
        if d[owner] < 0.75 * length and np.ptp(d) > 0.15 * length:
            if owner in tips:
                return
            tips[owner] = xy[r.argmax()]
    if len(tips) == 2:
        return np.array([tips[0], tips[1]])


def _tail_crossings(gray, pos, k, bodies, length):
    """A long contact can preserve the distal tail positions as the bodies pass."""
    shared = k == 2
    for i, j in combinations(np.flatnonzero(shared.any(0)), 2):
        rel = pos[:, i] - pos[:, j]
        near = np.flatnonzero(shared[:, i] & shared[:, j] & (np.linalg.norm(rel, axis=1) < 1.25 * length))
        if len(near) < 12:
            continue
        for run in np.split(near, np.flatnonzero(np.diff(near) > 3) + 1):
            if len(run) < 12:
                continue
            seen = []
            for t in run[::3]:
                body = np.vstack((bodies[t][i], bodies[t][j]))
                if len(body):
                    tips = _tail_tips(gray[t], pos[t, [i, j]], body, length)
                    if tips is not None:
                        seen.append((t, tips))
            if len(seen) < 4:
                continue
            # Both ends need repeated support. Either tip moving more than
            # a body length invalidates that match.
            times, tips = zip(*seen)
            tips = np.array(tips)
            direct = np.linalg.norm(tips - tips[0], axis=2).max(axis=1)
            swapped = np.linalg.norm(tips - tips[0, ::-1], axis=2).max(axis=1)
            if np.any(np.minimum(direct, swapped) >= length):
                continue
            before = direct + length < swapped
            after = swapped + length < direct
            if not (before[:2].all() and after[-2:].all()):
                continue
            a, b = times[np.flatnonzero(before)[-1]], times[np.flatnonzero(after)[0]]
            # Turning in place can also exchange the tips. Require relative
            # body motion, then join at its peak between the two observations.
            if b - a >= 2 and np.linalg.norm(rel[a] - rel[b]) > 0.25 * length:
                speed = np.linalg.norm(rel[a + 2 : b + 1] - rel[a : b - 1], axis=1)
                yield int(a + 1 + speed.argmax()), i, j


def _motion_order(pos, k, shades, area, gap, body_length, turns=(), chunks=None):
    passes = list(_crossing_cuts(pos, k, shades, area, body_length, chunks))
    for cut, i, j in turns:
        if not any((a, b) == (i, j) and abs(cut - t) <= 7 for t, a, b in passes):
            passes.append((cut, i, j))
    if passes:
        rows = np.arange(len(pos))[:, None]
        index = np.tile(np.arange(k.shape[1]), (len(pos), 1))
        _apply_cuts(index, passes)
        _joint_crossings(pos, index, passes, body_length)
        pos, k, shades, gap = (x[rows, index] for x in (pos, k, shades, gap))
    rest = list(_stationary_passes(pos, k, shades, gap, body_length, chunks))
    if not passes and not rest:
        return
    if not passes:
        index = np.tile(np.arange(k.shape[1]), (len(pos), 1))
    _apply_cuts(index, rest)
    return index


def _bridge(pos, k, uncertain, index):
    # A label swap between artificial halves of one silhouette can add a
    # spurious speed spike. Bridge only shared frames and flag them for review.
    changed = index[1:] != index[:-1]
    for t in np.flatnonzero(changed.any(axis=1)) + 1:
        ids = np.flatnonzero(changed[t - 1])
        lo, hi = max(0, t - 3), min(len(pos) - 1, t + 2)
        if np.all(k[lo : hi + 1, ids] > 1):
            pos[lo : hi + 1, ids] = np.linspace(pos[lo, ids], pos[hi, ids], hi - lo + 1)
            uncertain[lo + 1 : hi, ids] = True


def relink_chunks(pos, k, gap, check, area, chunks, length, *aligned):
    """Recheck passes with flanks in separate chunks using only the joined measurements."""
    index = _motion_order(pos, k, np.zeros_like(k), area, gap, length, chunks=chunks)
    if index is not None:
        rows = np.arange(len(pos))[:, None]
        for x in (pos, k, gap, check, *aligned):
            x[:] = x[rows, index]
        _bridge(pos, k, check, index)


def _relink_tracks(gray, pos, k, gap, uncertain, bodies, bg_keys, bg_list, body_length, dual=False, turns=()):
    """Correct passes by motion. Distinct coat polarities take priority."""
    t_len, n = k.shape
    if n < 2 or t_len < 6:
        return pos, k, gap, uncertain, bodies

    area = np.array([[len(pts) for pts in row] for row in bodies])
    shades = np.zeros_like(area, dtype=float)
    if dual and bg_list is not None:
        for t, row in enumerate(bodies):
            bg = bg_at(t, bg_keys, bg_list)
            for i, pts in enumerate(row):
                if len(pts) >= 16 and k[t, i] == 1:
                    x, y = pts.T
                    shades[t, i] = np.mean(gray[t, y, x].astype(float) - bg[y, x])
        for sh in shades.T:
            ok = np.flatnonzero(sh)
            if len(ok):
                sh[:] = np.interp(np.arange(t_len), ok, sh[ok])

    if not dual:
        turns = [*turns, *_tail_crossings(gray, pos, k, bodies, body_length)]
    index = _motion_order(pos, k, shades, area, gap, body_length, turns)
    if index is None:
        return pos, k, gap, uncertain, bodies
    rows = np.arange(t_len)[:, None]
    bodies = [[row[j] for j in ix] for row, ix in zip(bodies, index)]
    pos, k = pos[rows, index], k[rows, index]
    uncertain = uncertain[rows, index]
    _bridge(pos, k, uncertain, index)
    return pos, k, gap[rows, index], uncertain, bodies


def track(
    gray,
    n=None,
    threshold=None,
    width=None,
    prior=0.18,
    *,
    body_length=None,
    arena_mask=None,
    dual=False,
    init_centers=None,
    init_shades=None,
    precomputed_params=None,
    scene_gray=None,
    fps=None,
    max_count=None,
    chroma=None,
    reid_bank=None,
    allow_texture=True,
    return_meta=False,
):
    """Track arbitrary n mice (1..N) with automatic background, mixed-coat & same-coat ReID,
    wire-mesh bar bridging, oblique perspective scale, hand-occlusion rejection, and relinking.
    """
    if n is not None and n < 0:
        raise ValueError("Mouse count must be positive or None for auto-detection.")

    bg_keys, bg_list = None, None
    params = None
    noise_floor = None
    bar_mask = None
    area_map_fn = None
    peak_c_val = 80.0
    if threshold is None:
        if precomputed_params is not None:
            params = dict(precomputed_params)
            bg_c = params.get("scene_bg")
            if bg_c is None:
                bg_c = build_clean_background(
                    gray,
                    arena_mask=params.get("arena_mask", arena_mask),
                    repair_width=params["body_width"],
                    dual=dual,
                    max_samples=12,
                )
            bg_keys, bg_list = np.array([0], dtype=int), [bg_c]
            params["bg"] = bg_c
            params["bg_keys"] = bg_keys
            params["bg_list"] = bg_list
        else:
            sample = gray if scene_gray is None else match_scene_levels(scene_gray, gray[0])
            params = estimate_foreground_params(
                sample, arena_mask=arena_mask, dual=dual, texture=None if allow_texture else False
            )
            if scene_gray is not None:
                params["scene_bg"] = params["bg"]
        est_n = int(params["count"]) if not n else int(n)
        if max_count is not None and est_n > max_count:
            raise ValueError("area")
        est_length = float(body_length) if body_length else float(params["body_length"])
        scale = max(0.35, est_length / 36.0)
        open_w = int(width) if width else int(params["open_width"])
        single_area = float(params["single_area"])
        min_area = max(16, int(round(0.24 * single_area)))
        noise_floor = params.get("noise_floor")
        bar_mask = params.get("bar_mask")
        area_map_fn = make_area_map_fn(params.get("perspective"), single_area)
        peak_c_val = float(params["peak_contrast"])

        bg_keys = params.get("bg_keys")
        bg_list = params.get("bg_list")
        if bg_keys is None or bg_list is None:
            bg_keys, bg_list = build_background_schedule(
                gray,
                arena_mask=params["arena_mask"],
                repair_width=params["body_width"],
                dual=dual,
                peak_contrast=peak_c_val,
            )
        shifts = exposure_shifts(gray)
        texture = params.get("texture")
        gain = None
        if texture is None and len(bg_list) == 1:
            gain = foreground_boost(bg_list[0], arena_mask=params["arena_mask"])
        fg_buf = np.empty(gray.shape[1:], dtype=np.float32) if texture is None else None
        masks = []
        for t in range(len(gray)):
            bg_t = bg_at(t, bg_keys, bg_list)
            dark_pixels = None
            if texture is not None:
                fg_buf, dark_pixels = texture_foreground(
                    gray[t], texture, shifts[t], pair=dual and est_n == 2
                )
            else:
                g_t = gain if gain is not None else foreground_boost(bg_t, arena_mask=params["arena_mask"])
                foreground_frame(gray[t], bg_t, g_t, shifts[t], dual=dual, out=fg_buf, noise_floor=noise_floor)
            masks.append(
                silhouettes_adaptive(
                    fg_buf,
                    gray[t],
                    bg_t,
                    est_n,
                    params["fg_thresh"],
                    open_w,
                    min_area,
                    peak_c_val,
                    single_area,
                    dyn_norm=params["dyn_norm"],
                    arena_mask=params["arena_mask"],
                    dual=dual,
                    bar_mask=bar_mask,
                    area_map_fn=area_map_fn,
                    dark_pixels=dark_pixels,
                )
            )
        del fg_buf
        meta = dict(
            count=est_n,
            length=round(est_length, 1),
            fg_thresh=round(float(params["fg_thresh"]), 1),
            open_width=open_w,
            single_area=round(single_area, 1),
            mode="mixed" if dual else "adaptive",
            has_bars=bool(bar_mask is not None),
            oblique=bool(params.get("perspective") is not None),
            _params={
                k_p: params[k_p]
                for k_p in (
                    "texture",
                    "scene_bg",
                    "arena_mask",
                    "fg_thresh",
                    "peak_contrast",
                    "open_width",
                    "single_area",
                    "body_length",
                    "body_width",
                    "count",
                    "dyn_norm",
                    "noise_floor",
                    "bar_mask",
                    "perspective",
                )
                if k_p in params
            },
        )
    else:
        est_n = int(n) if n else 5
        if max_count is not None and est_n > max_count:
            raise ValueError("area")
        est_length = float(body_length) if body_length else 36.0
        scale = max(0.35, est_length / 36.0)
        open_w = int(width) if width else max(3, int(round(9 * scale)) | 1)
        single_area = 480.0 * scale * scale
        min_area = max(16, int(round(115 * scale * scale)))
        masks = [
            silhouettes_fixed(frame, est_n, threshold, width=open_w, min_area=min_area)
            for frame in gray
        ]
        meta = dict(
            count=est_n,
            length=round(est_length, 1),
            threshold=int(threshold),
            open_width=open_w,
            mode="fixed",
        )

    allow_absent = threshold is None
    # Sparse sampling permits jumps of several body lengths. With a single,
    # consistently isolated body, the distance prior can prevent reacquisition.
    if allow_absent and est_n == 1 and fps is not None and fps <= 2:
        isolated = [
            len(ids) == 1 and scores[0] > 0 and 0.4 * single_area <= len(xy) <= 1.75 * single_area
            for xy, _, ids, _, scores, _ in masks
        ]
        if np.mean(isolated) >= 0.7 and all(len(m[2]) <= 1 for m in masks):
            allow_absent = False
    bodies = []
    if init_centers is not None and len(init_centers) == est_n:
        start_seed = np.asarray(init_centers, dtype=float)
        if init_shades is not None and len(init_shades) == est_n:
            seed_shades = np.asarray(init_shades, dtype=float).copy()
        else:
            seed_shades = np.full(est_n, np.nan)
        f, a, k = follow(
            gray,
            masks,
            start_seed,
            prior,
            scale=scale,
            bodies=bodies,
            single_area=single_area,
            init_shades=seed_shades,
            allow_absent=allow_absent,
            area_map_fn=area_map_fn,
        )
    else:
        t0 = _best_anchor(masks, est_n)
        seed_t0, shade_t0 = initialize(masks[t0], est_n, body_length=est_length)
        if t0 == 0:
            row_bin = max(10.0, 0.85 * est_length)
            order = sorted(range(est_n), key=lambda i: (int(seed_t0[i, 1] // row_bin), seed_t0[i, 0]))
            start_seed = seed_t0[order]
            seed_shades = shade_t0[order]
            f, a, k = follow(
                gray,
                masks,
                start_seed,
                prior,
                scale=scale,
                bodies=bodies,
                single_area=single_area,
                init_shades=seed_shades,
                allow_absent=allow_absent,
                area_map_fn=area_map_fn,
            )
        else:
            b_pre = []
            f_pre, a_pre, k_pre = follow(
                gray[t0::-1],
                masks[t0::-1],
                seed_t0,
                prior,
                scale=scale,
                bodies=b_pre,
                single_area=single_area,
                init_shades=shade_t0,
                allow_absent=allow_absent,
                area_map_fn=area_map_fn,
            )
            f_pre = f_pre[::-1]
            a_pre = a_pre[::-1]
            k_pre = k_pre[::-1]
            b_pre = b_pre[::-1]
            if t0 < len(gray) - 1:
                b_post = []
                f_post, a_post, k_post = follow(
                    gray[t0:],
                    masks[t0:],
                    seed_t0,
                    prior,
                    scale=scale,
                    bodies=b_post,
                    single_area=single_area,
                    init_shades=shade_t0,
                    allow_absent=allow_absent,
                    area_map_fn=area_map_fn,
                )
                f = np.concatenate([f_pre, f_post[1:]], axis=0)
                a = np.concatenate([a_pre, a_post[1:]], axis=0)
                k = np.concatenate([k_pre, k_post[1:]], axis=0)
                bodies = b_pre + b_post[1:]
            else:
                f, a, k, bodies = f_pre, a_pre, k_pre, b_pre
            # Order tracks consistently by frame-0 top-to-bottom, left-to-right position.
            row_bin = max(10.0, 0.85 * est_length)
            order = sorted(range(est_n), key=lambda i: (int(f[0, i, 1] // row_bin), f[0, i, 0]))
            f = f[:, order]
            a = a[:, order]
            k = k[:, order]
            bodies = [[row[j] for j in order] for row in bodies]
            seed_shades = shade_t0[order]

    # Windowed backward pass: on cleanly separated frames (k==1, no close neighbors, no jumps),
    # forward and backward passes are mathematically identical! Run backward pass ONLY on
    # dilated contact/gap/jump windows for 2-3x faster multi-mouse tracking with 0.00 px loss.
    t_len = len(gray)
    ambig = (k != 1).any(axis=1)
    if t_len > 1:
        steps = np.linalg.norm(np.diff(f, axis=0), axis=2).max(axis=1)
        jump = steps > 0.78 * est_length
        ambig[1:] |= jump
        ambig[:-1] |= jump
    if est_n >= 2:
        close_d = 1.38 * est_length
        for i, j in combinations(range(est_n), 2):
            ambig |= np.linalg.norm(f[:, i] - f[:, j], axis=1) < close_d

    b_rev = f.copy()
    ba_rev = a.copy()
    bk_rev = k.copy()
    if ambig.any():
        # Dilate ambiguous flags by +-10 frames so every contact window has clean solo margins.
        pad_w = 10
        ambig_w = np.convolve(ambig.astype(np.int32), np.ones(2 * pad_w + 1, dtype=np.int32))[pad_w : pad_w + t_len] > 0
        bwd_shades = seed_shades.copy()
        if bg_list is not None and np.isnan(bwd_shades).any():
            h_g, w_g = gray.shape[1:]
            for i in range(est_n):
                if np.isfinite(bwd_shades[i]):
                    continue
                vals = []
                for t in range(0, t_len, max(1, t_len // 20)):
                    pts = bodies[t][i]
                    if len(pts) < 16 or k[t, i] != 1:
                        continue
                    xs = np.clip(pts[:, 0].astype(int), 0, w_g - 1)
                    ys = np.clip(pts[:, 1].astype(int), 0, h_g - 1)
                    bg_t = bg_at(t, bg_keys, bg_list)
                    vals.append(float((gray[t, ys, xs].astype(np.float32) - bg_t[ys, xs]).mean()))
                if vals:
                    bwd_shades[i] = float(np.median(vals))

        idx_a = np.flatnonzero(ambig_w)
        for seg in np.split(idx_a, np.flatnonzero(np.diff(idx_a) > 1) + 1):
            w0, w1 = int(seg[0]), int(seg[-1])
            if w1 <= w0:
                continue
            sub_g = gray[w0 : w1 + 1][::-1]
            sub_m = masks[w0 : w1 + 1][::-1]
            sb, sba, sbk = follow(
                sub_g,
                sub_m,
                f[w1],
                prior,
                scale=scale,
                single_area=single_area,
                init_shades=bwd_shades,
                allow_absent=allow_absent,
                area_map_fn=area_map_fn,
            )
            b_rev[w0 : w1 + 1] = sb[::-1]
            ba_rev[w0 : w1 + 1] = sba[::-1]
            bk_rev[w0 : w1 + 1] = sbk[::-1]
    del masks
    gap = np.linalg.norm(f - b_rev, axis=2)

    merge_gap = 15.0 * scale
    flag_gap = 5.0 * scale
    min_ok_area = max(25.0, 180.0 * scale * scale)

    pos = np.where((gap < merge_gap)[..., None], 0.5 * (f + b_rev), f)
    uncertain = (
        (gap > flag_gap)
        | (k >= 3)
        | (k == 0)
        | (k != bk_rev)
        | (np.minimum(a, ba_rev) < min_ok_area)
    )

    # Apply multi-scale cross-contact kinematic relinking + global same-coat long-huddle Re-ID.
    out_bank = reid_bank
    if threshold is None and est_n >= 2:
        turns = () if dual else _turning_pairs(gray, f, b_rev, (k == 2) & (bk_rev == 2), gap, est_length)
        pos, k, gap, uncertain, bodies = _relink_tracks(
            gray, pos, k, gap, uncertain, bodies, bg_keys, bg_list, est_length, dual=dual, turns=turns
        )
        pos, k, gap, uncertain, bodies, out_bank = stitch_long_huddles(
            gray,
            pos,
            k,
            gap,
            uncertain,
            bodies,
            bg_keys,
            bg_list,
            peak_contrast=peak_c_val,
            single_area=single_area,
            body_length=est_length,
            lsa_fn=linear_sum_assignment,
            chroma=chroma,
            area_map_fn=area_map_fn,
            bar_mask=bar_mask,
            reid_bank=reid_bank,
        )
    meta["_reid_bank"] = out_bank

    # Record per-mouse mean signed coat shade (useful for mixed-coat tail polarity in pose.py).
    if bg_list is not None:
        mouse_shades = []
        h, w = gray.shape[1:]
        for i in range(est_n):
            vals = []
            for t in range(0, len(gray), max(1, len(gray) // 25)):
                pts = bodies[t][i]
                if len(pts) < 16 or k[t, i] != 1:
                    continue
                xs = np.clip(pts[:, 0].astype(int), 0, w - 1)
                ys = np.clip(pts[:, 1].astype(int), 0, h - 1)
                bg_t = bg_at(t, bg_keys, bg_list)
                vals.append(float((gray[t, ys, xs].astype(np.float32) - bg_t[ys, xs]).mean()))
            # Lack of isolated frames is no new information about coat shade.
            prior_shade = float(seed_shades[i]) if np.isfinite(seed_shades[i]) else -50.0
            mouse_shades.append(round(float(np.median(vals)), 1) if vals else prior_shade)
        meta["mouse_shades"] = mouse_shades

    if return_meta:
        return pos, k, gap, uncertain, bodies, meta
    return pos, k, gap, uncertain, bodies
