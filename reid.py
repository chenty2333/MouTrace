"""Zero-neural-network same-coat long-huddle Re-Identification (Tracklet Graph Stitching).

Estimates mouse identities after multi-mouse huddles, pile-ups or occlusions
using a 12-D rotation- and illumination-invariant
online identity fingerprint:
  - Morphometrics (3D): local-scale-normalized log area, torso width, torso length
  - Normalized fur reflectance (5D): q15, q50, q85, core-vs-rim gradient, interior texture
  - Optional 1/4-res Lab chroma (4D): median (a*, b*) and chroma spread (when video is color)

Self-calibrating Fisher SNR weighting automatically locks onto whatever individual traits
separate mice in the current video (body size, build, coat shade, sheen, ear-tag/dye mark,
fur texture) while dropping smoothly to zero on identical clones to prevent false swaps.
"""

from itertools import combinations

import numpy as np

from arena import bg_at


# Minimum physical measurement variance per feature so low-sample noise never inflates Fisher SNR.
_FLOOR_VAR = np.array(
    [
        0.0040,  # log_area (~6% measurement jitter floor)
        0.0045,  # rel_width
        0.0080,  # rel_len
        0.0016,  # q15 reflectance
        0.0012,  # q50 reflectance
        0.0016,  # q85 reflectance
        0.0014,  # core - rim gradient
        0.0012,  # interior texture std
        1.4000,  # Lab a* median
        1.4000,  # Lab b* median
        1.2000,  # Lab a* IQR
        1.2000,  # Lab b* IQR
    ],
    dtype=np.float64,
)


def extract_body_signature(
    gray_t,
    bg_t,
    pts,
    peak_contrast,
    local_single_area,
    body_length,
    *,
    chroma_t=None,
    chroma_scale=0.25,
    bar_mask=None,
):
    """Extract a 12-D invariant appearance + morphometric fingerprint from one solo body."""
    n_pts = len(pts)
    if n_pts < 24:
        return None
    h, w = gray_t.shape
    xs = np.clip(pts[:, 0].astype(np.int32), 0, w - 1)
    ys = np.clip(pts[:, 1].astype(np.int32), 0, h - 1)

    if bar_mask is not None:
        keep = bar_mask[ys, xs] == 0
        if int(keep.sum()) < 20:
            return None
        xs, ys = xs[keep], ys[keep]
        n_eff = len(xs)
    else:
        n_eff = n_pts

    # Subsample dense silhouettes for fast exact moments (<0.03 ms).
    step = max(1, n_eff // 220) if n_eff > 260 else 1
    sx = xs[::step].astype(np.float32)
    sy = ys[::step].astype(np.float32)
    m = len(sx)
    cx = float(sx.mean())
    cy = float(sy.mean())
    dx = sx - cx
    dy = sy - cy
    inv_m = 1.0 / max(1, m - 1)
    c00 = float(np.dot(dx, dx)) * inv_m
    c11 = float(np.dot(dy, dy)) * inv_m
    c01 = float(np.dot(dx, dy)) * inv_m
    tr = c00 + c11
    disc = float(np.sqrt(max(0.0, (c00 - c11) * (c00 - c11) + 4.0 * c01 * c01)))
    eig1 = max(1.0, 0.5 * (tr + disc))
    eig0 = max(1.0, 0.5 * (tr - disc))

    # 1-3: Scale-normalized morphometrics
    a0 = max(20.0, float(local_single_area))
    bl = max(8.0, float(body_length))
    log_area = float(np.log(max(16.0, float(n_pts)) / a0))
    rel_width = float(np.sqrt(eig0) / (0.25 * bl))
    rel_len = float(np.sqrt(eig1) / (0.50 * bl))

    # 4-8: Illumination-normalized fur reflectance distribution & radial profile
    scale_c = max(25.0, float(peak_contrast))
    g_vals = gray_t[ys[::step], xs[::step]].astype(np.float32)
    if bg_t is not None:
        b_vals = bg_t[ys[::step], xs[::step]].astype(np.float32)
        nv = (b_vals - g_vals) / np.float32(scale_c)
    else:
        nv = (np.float32(128.0) - g_vals) / np.float32(scale_c)

    nv_s = np.sort(nv)
    q15 = float(nv_s[int(0.15 * (m - 1))])
    q50 = float(nv_s[int(0.50 * (m - 1))])
    q85 = float(nv_s[int(0.85 * (m - 1))])

    # Radial core vs rim profile (Mahalanobis distance from body center separates core back from flank rim)
    det_c = max(1.0, c00 * c11 - c01 * c01)
    r2 = (c11 * dx * dx - 2.0 * c01 * dx * dy + c00 * dy * dy) / det_c
    core = r2 <= 1.25
    rim = ~core
    if int(core.sum()) >= 6 and int(rim.sum()) >= 6:
        core_rim = float(nv[core].mean() - nv[rim].mean())
        tex_std = float(nv[core].std())
    else:
        core_rim = 0.0
        tex_std = float(nv.std())

    # 9-12: Optional 1/4-res Lab chroma fingerprint (0 cost on grayscale videos)
    if chroma_t is not None:
        ch_h, ch_w = chroma_t.shape[:2]
        cxs = np.clip((sx * chroma_scale).astype(np.int32), 0, ch_w - 1)
        cys = np.clip((sy * chroma_scale).astype(np.int32), 0, ch_h - 1)
        ab = chroma_t[cys, cxs].astype(np.float32)
        a_s = np.sort(ab[:, 0])
        b_s = np.sort(ab[:, 1])
        a_med = float(a_s[m // 2])
        b_med = float(b_s[m // 2])
        a_iqr = float(a_s[int(0.85 * (m - 1))] - a_s[int(0.15 * (m - 1))])
        b_iqr = float(b_s[int(0.85 * (m - 1))] - b_s[int(0.15 * (m - 1))])
    else:
        a_med = b_med = a_iqr = b_iqr = 0.0

    return np.array(
        [log_area, rel_width, rel_len, q15, q50, q85, core_rim, tex_std, a_med, b_med, a_iqr, b_iqr],
        dtype=np.float64,
    )


def _find_huddle_episodes(pos, k, body_length):
    """Find maximal contiguous multi-mouse huddle/occlusion episodes `(t_start, t_end, group_list)`."""
    t_len, n = pos.shape[:2]
    if n < 2 or t_len < 10:
        return []
    close_r = 1.32 * body_length
    shared_r = 1.65 * body_length

    # Per-frame adjacency between interacting mice.
    adj = np.zeros((t_len, n, n), dtype=bool)
    for i, j in combinations(range(n), 2):
        d = np.linalg.norm(pos[:, i] - pos[:, j], axis=1)
        touch = (d < close_r) | ((d < shared_r) & ((k[:, i] != 1) | (k[:, j] != 1)))
        adj[:, i, j] = touch
        adj[:, j, i] = touch

    any_touch = adj.any(axis=(1, 2))
    if not any_touch.any():
        return []

    # Bridge tiny 1-4 frame separations inside one prolonged huddle so episodes stay clean.
    idx = np.flatnonzero(any_touch)
    episodes = []
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > 5) + 1):
        t0, t1 = int(run[0]), int(run[-1])
        # Connected components of all mice that interacted during [t0, t1].
        union_adj = adj[t0 : t1 + 1].any(axis=0)
        seen = [False] * n
        for seed in range(n):
            if seen[seed] or not union_adj[seed].any():
                continue
            comp = []
            stack = [seed]
            seen[seed] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in np.flatnonzero(union_adj[u]):
                    if not seen[v]:
                        seen[v] = True
                        stack.append(int(v))
            if len(comp) >= 2:
                episodes.append((t0, t1, sorted(comp)))
    return episodes


def _collect_window_sigs(
    gray,
    bodies,
    pos,
    k,
    uncertain,
    bg_keys,
    bg_list,
    peak_contrast,
    single_area,
    body_length,
    mouse_idx,
    t_lo,
    t_hi,
    *,
    max_samples=32,
    chroma=None,
    area_map_fn=None,
    bar_mask=None,
):
    """Collect clean solo signatures for one mouse in `[t_lo, t_hi]`."""
    t_len, n = pos.shape[:2]
    t_lo = max(0, int(t_lo))
    t_hi = min(t_len - 1, int(t_hi))
    if t_hi < t_lo:
        return np.empty((0, 12), dtype=np.float64)

    h, w = gray.shape[1:]
    min_sep = 1.25 * body_length
    candidates = []
    for t in range(t_lo, t_hi + 1):
        if k[t, mouse_idx] != 1 or uncertain[t, mouse_idx]:
            continue
        pts = bodies[t][mouse_idx]
        if len(pts) < 24:
            continue
        # Reject frames where the mouse touches the frame edge (clipped area distorts morphometrics).
        px_min_x, px_max_x = int(pts[:, 0].min()), int(pts[:, 0].max())
        px_min_y, px_max_y = int(pts[:, 1].min()), int(pts[:, 1].max())
        if px_min_x <= 1 or px_min_y <= 1 or px_max_x >= w - 2 or px_max_y >= h - 2:
            continue
        # Require clean distance from all other mice.
        if n >= 2:
            p_i = pos[t, mouse_idx]
            dists = [float(np.hypot(p_i[0] - pos[t, j, 0], p_i[1] - pos[t, j, 1])) for j in range(n) if j != mouse_idx]
            if min(dists) < min_sep:
                continue
        candidates.append(t)

    if not candidates:
        return np.empty((0, 12), dtype=np.float64)
    if len(candidates) > max_samples:
        pick = np.linspace(0, len(candidates) - 1, max_samples, dtype=int)
        candidates = [candidates[p] for p in pick]

    ch_scale = float(chroma.shape[2]) / float(w) if chroma is not None else 0.25
    sigs = []
    for t in candidates:
        bg_t = bg_at(t, bg_keys, bg_list) if bg_list is not None else None
        loc_a0 = area_map_fn(float(pos[t, mouse_idx, 1])) if area_map_fn is not None else single_area
        s = extract_body_signature(
            gray[t],
            bg_t,
            bodies[t][mouse_idx],
            peak_contrast,
            loc_a0,
            body_length,
            chroma_t=chroma[t] if chroma is not None else None,
            chroma_scale=ch_scale,
            bar_mask=bar_mask,
        )
        if s is not None:
            sigs.append(s)
    return np.asarray(sigs, dtype=np.float64) if sigs else np.empty((0, 12), dtype=np.float64)


def _solve_best_and_second(cost, lsa_fn):
    """Return `(best_cols, best_cost, second_best_cost)` for an M x M assignment matrix."""
    m = len(cost)
    _, best_cols = lsa_fn(cost)
    best_cost = float(sum(cost[r, best_cols[r]] for r in range(m)))
    second = np.inf
    # Murty-style single-edge exclusion yields exact second-best assignment cost in O(M * M^3).
    for r in range(m):
        c_mod = cost.copy()
        c_mod[r, best_cols[r]] = 1e9
        _, alt_cols = lsa_fn(c_mod)
        alt_cost = float(sum(c_mod[rr, alt_cols[rr]] for rr in range(m)))
        if alt_cost < second:
            second = alt_cost
    return best_cols, best_cost, second


def _continuous_cut(pos, group, assignment, t0, t1, body_length):
    """Only allow an appearance match where the corresponding tracks can meet."""
    moved = np.flatnonzero(assignment != np.arange(len(group)))
    before = np.asarray(group)[moved]
    after = np.asarray(group)[assignment[moved]]
    cuts = np.arange(max(1, t0), min(len(pos), t1 + 2))
    prev = pos[cuts - 1][:, before]
    jump = np.linalg.norm(pos[cuts][:, after] - prev, axis=2)
    keep = np.linalg.norm(pos[cuts][:, before] - prev, axis=2)
    # Fast motion is allowed if stitching improves an existing discontinuity.
    excess = (jump - np.maximum(0.55 * body_length, keep)).max(axis=1)
    valid = np.flatnonzero(excess <= 0)
    if not len(valid):
        return None
    return int(cuts[valid[jump[valid].sum(axis=1).argmin()]])


def stitch_long_huddles(
    gray,
    pos,
    k,
    gap,
    uncertain,
    bodies,
    bg_keys,
    bg_list,
    *,
    peak_contrast,
    single_area,
    body_length,
    lsa_fn,
    chroma=None,
    area_map_fn=None,
    bar_mask=None,
    reid_bank=None,
):
    """Stitch huddles using clean solo observations carried across chunks."""
    t_len, n = pos.shape[:2]
    if n < 2 or t_len < 12:
        return pos, k, gap, uncertain, bodies, reid_bank

    episodes = _find_huddle_episodes(pos, k, body_length)
    n_dim = 12 if chroma is not None else 8

    # Initialize or reuse persistent per-mouse appearance bank: list of (sum_x, sum_x2, count).
    if reid_bank is None or len(reid_bank) != n:
        bank = [
            {"sum": np.zeros(12, dtype=np.float64), "sq": np.zeros(12, dtype=np.float64), "n": 0}
            for _ in range(n)
        ]
    else:
        bank = reid_bank

    def update_bank(idx_m, sigs):
        if len(sigs) == 0:
            return
        # Limit older samples to 120 effective observations.
        b = bank[idx_m]
        if b["n"] > 120:
            scale_b = 120.0 / b["n"]
            b["sum"] *= scale_b
            b["sq"] *= scale_b
            b["n"] = 120.0
        b["sum"] += sigs.sum(axis=0)
        b["sq"] += (sigs * sigs).sum(axis=0)
        b["n"] += len(sigs)

    def collect(i, start, end, limit=32):
        return _collect_window_sigs(
            gray, bodies, pos, k, uncertain, bg_keys, bg_list,
            peak_contrast, single_area, body_length, i, start, end,
            max_samples=limit, chroma=chroma, area_map_fn=area_map_fn, bar_mask=bar_mask,
        )

    # Build the first chunk's bank even if every animal starts out alone.
    # Otherwise contacts at the next chunk boundary have no reference.
    last_updated = np.zeros(n, dtype=int)
    for ep_idx, (t0, t1, group) in enumerate(episodes):
        m = len(group)
        for i in group:
            update_bank(i, collect(i, max(last_updated[i], t0 - 65), t0 - 2))
            last_updated[i] = t1 + 1
        if any(bank[i]["n"] < 4 for i in group):
            continue
        pre_means = np.array([bank[i]["sum"][:n_dim] / bank[i]["n"] for i in group])
        pre_sq = np.array([bank[i]["sq"][:n_dim] / bank[i]["n"] for i in group])
        pre_vars = np.maximum(0.0, pre_sq - pre_means * pre_means)

        # A clean exit window stops at the next contact involving any member.
        hi = min(t_len - 1, t1 + 75)
        for nt0, _, ngroup in episodes[ep_idx + 1 :]:
            if nt0 > hi + 1:
                break
            if any(g in ngroup for g in group):
                hi = nt0 - 2
                break
        post_sigs_list = [collect(i, t1 + 2, hi) for i in group]
        if any(len(s) < 4 for s in post_sigs_list):
            continue
        post_means = np.array([s[:, :n_dim].mean(axis=0) for s in post_sigs_list])
        post_vars = np.array([s[:, :n_dim].var(axis=0) for s in post_sigs_list])

        # Only trust traits that separate the group on both sides. Shadows
        # and clipped silhouettes can create large one-sided differences.
        within_var = np.maximum(
            0.5 * (np.median(pre_vars, axis=0) + np.median(post_vars, axis=0)),
            _FLOOR_VAR[:n_dim],
        )
        between_var = np.minimum(pre_means.var(axis=0), post_means.var(axis=0))
        snr = between_var / within_var
        fisher = np.clip(snr - 0.80, 0.0, 12.0)

        # A weighted mean keeps decision margins comparable across feature counts.
        total_f = float(fisher.sum())
        if total_f < 0.75:
            # No reliable appearance evidence to override motion.
            for gi, mouse_j in enumerate(group):
                update_bank(mouse_j, post_sigs_list[gi])
                last_updated[mouse_j] = hi + 1
            continue

        # Standardized squared Mahalanobis distance weighted by Fisher SNR.
        diff = pre_means[:, None, :] - post_means[None, :, :]
        w_feat = fisher / (within_var * total_f)
        cost = (diff * diff * w_feat[None, None, :]).sum(axis=2)

        best_cols, best_cost, second_cost = _solve_best_and_second(cost, lsa_fn)
        ident_cost = float(np.trace(cost))
        moved = np.flatnonzero(best_cols != np.arange(m))
        n_changed = len(moved)

        # A group-wide gain can be driven by a single clipped or shadowed
        # body. Require an improvement for each animal whose label changes.
        if n_changed and np.all(cost[moved, best_cols[moved]] < cost[moved, moved]):
            gain_per_mouse = (ident_cost - best_cost) / float(n_changed)
            runner_margin = (second_cost - best_cost) / float(n_changed)
            t_cut = _continuous_cut(pos, group, best_cols, t0, t1, body_length)
            if gain_per_mouse >= 1.80 and runner_margin >= 0.90 and t_cut is not None:
                perm_full = np.arange(n, dtype=int)
                for gi, mouse_i in enumerate(group):
                    perm_full[mouse_i] = group[int(best_cols[gi])]
                pos[t_cut:] = pos[t_cut:][:, perm_full]
                k[t_cut:] = k[t_cut:][:, perm_full]
                gap[t_cut:] = gap[t_cut:][:, perm_full]
                uncertain[t_cut:] = uncertain[t_cut:][:, perm_full]
                for tt in range(t_cut, t_len):
                    row = bodies[tt]
                    bodies[tt] = [row[int(perm_full[idx_m])] for idx_m in range(n)]
                # Later groups were detected before this reassignment, so
                # their column indices must follow the same animals too.
                inv = np.argsort(perm_full)
                for _, _, other in episodes[ep_idx + 1 :]:
                    other[:] = [int(inv[i]) for i in other]
                post_sigs_list = [post_sigs_list[int(best_cols[gi])] for gi in range(m)]

        for gi, mouse_i in enumerate(group):
            update_bank(mouse_i, post_sigs_list[gi])
            last_updated[mouse_i] = hi + 1

    for i, start in enumerate(last_updated):
        if start < t_len:
            update_bank(i, collect(i, start, t_len - 1, limit=20))
    return pos, k, gap, uncertain, bodies, bank
