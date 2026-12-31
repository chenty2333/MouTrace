"""Kinematic descriptions, not inferred intent. Intervals are [start, stop)."""
from itertools import combinations, pairwise
from math import isfinite
import numpy as np

STATES = ('low', 'move', 'fast', 'unknown')
UNKNOWN = STATES.index('unknown')


def mouse_ids(n):
    """Unique human-readable labels for any number of mice."""
    if n <= 26:
        return [chr(65 + i) for i in range(n)]
    return [f'M{i + 1}' for i in range(n)]


def pair_tag(names, indices):
    if len(indices) == 1:
        return names[indices[0]]
    sep = '' if all(len(names[i]) == 1 for i in indices) else '-'
    return sep.join(names[i] for i in indices)


def runs(values):
    if not len(values):
        return
    boundaries = np.r_[0, np.flatnonzero(values[1:] != values[:-1])+1, len(values)]
    for a, b in zip(boundaries, boundaries[1:]):
        yield int(a), int(b), values[a]


def gait(speed, length, hold):
    # Different entry and exit speeds prevent flicker near a threshold.
    state = np.empty(len(speed), dtype=np.uint8)
    current = pending = UNKNOWN
    streak = 0
    for t, v in enumerate((speed/length).tolist()):
        if not isfinite(v):
            state[t] = UNKNOWN
            current = pending = UNKNOWN
            streak = 0
            continue
        fast = v >= (1.6 if current == 2 else 2.)
        moving = v >= (.35 if current in (1, 2) else .5)
        candidate = 2 if fast else int(moving)
        streak = streak+1 if candidate == pending else 1
        pending = candidate
        state[t] = current
        if streak >= hold and candidate != current:
            current = candidate
            state[t-hold+1:t+1] = current
    return state


def motion(pos, sizes, fps, length, hold):
    """Smooth within each track segment. Measure only contiguous visible steps."""
    visible = np.isfinite(pos).all(axis=2)
    if sizes is not None:
        visible &= sizes > 0
    frames, n = visible.shape
    smooth = pos.astype(np.result_type(pos.dtype, np.float32), order='F')
    path = np.zeros((frames, n))
    speed = np.full((frames, n), np.nan)
    t = np.arange(frames)
    for i in range(n):
        seen = visible[:, i]
        p = smooth[:, i].copy()
        p[~seen] = np.nan
        # Reject only an isolated jump and immediate return, at sufficient frame rate.
        if hold > 1:
            jump = np.hypot(*np.diff(p, axis=0).T) > 2*length
            if jump.any():
                for a, b, high in runs(jump):
                    if high and b-a == 2 and np.linalg.norm(p[b]-p[a]) <= length:
                        seen[a+1] = False
        step = seen[1:] & seen[:-1]
        middle = step[1:] & step[:-1]
        # Keep segment endpoints exact. Use the widest complete binomial kernel.
        q = smooth[:, i]
        q[~seen] = np.nan
        q[1:-1][middle] = ((p[:-2] + 2*p[1:-1] + p[2:])/4)[middle]
        full = middle[:-2] & middle[2:]
        q[2:-2][full] = ((p[:-4] + 4*p[1:-3] + 6*p[2:-2] + 4*p[3:-1] + p[4:])/16)[full]

        # Speed averages path length over up to two valid steps on either side.
        # Using path rather than displacement also counts turns and reversals.
        delta = q[1:][step] - q[:-1][step]
        path[1:, i][step] = np.hypot(delta[:, 0], delta[:, 1])
        np.cumsum(path[:, i], out=path[:, i])
        lo, hi = t.copy(), t.copy()
        lo[1:] -= step
        lo[2:] -= middle
        hi[:-1] += step
        hi[:-2] += middle
        np.divide((path[hi, i]-path[lo, i])*fps, hi-lo, where=hi>lo, out=speed[:, i])
    return smooth, path, speed, visible


def approach(x, y, start, fps, length, visible=None):
    """Decompose a finite drop in separation into two signed radial contributions."""
    first = start - max(1, round(.6*fps))
    if first < 0 or (visible is not None and not visible[first:start+1].all()):
        return None
    a, b = x[first:start+1], y[first:start+1]
    r = b - a
    d = np.linalg.norm(r, axis=1)
    if d[0]-d[-1] < .5*length:
        return None
    # (r0 + r1)·(r0 - r1) / (|r0|+|r1|) equals |r0|-|r1|.
    unit = (r[1:]+r[:-1])/np.maximum(d[1:]+d[:-1], 1e-9)[:,None]
    return first, float((np.diff(a,axis=0)*unit).sum()), float(-(np.diff(b,axis=0)*unit).sum())


def proximity(events, visible, names):
    """Only starts and stops change the graph. Reuse labels throughout each interval."""
    frames, n = visible.shape
    changes = {0: [], frames: []}
    for e in events:
        if e['kind'] == 'near':
            for t in (e['start'], e['stop']):
                changes.setdefault(t, []).append(e['members'])
    neighbors = np.empty((frames, n), dtype=object)
    group = np.empty((frames, n), dtype=np.int32)
    adjacent = [set() for _ in names]
    labels = [''] * n
    sep = '' if n <= 26 else ','
    for a, b in pairwise(sorted(changes)):
        for i, j in changes[a]:
            adjacent[i] ^= {j}
            adjacent[j] ^= {i}
        for i in {k for pair in changes[a] for k in pair}:
            labels[i] = sep.join(names[j] for j in sorted(adjacent[i]))
        components = [{i} for i in range(n)]
        for i, links in enumerate(adjacent):
            for j in links:
                if components[i] is not components[j]:
                    merged = components[i] | components[j]
                    for k in merged:
                        components[k] = merged
        group[a:b] = [len(c) for c in components]
        neighbors[a:b] = labels
    group[~visible] = 0
    return neighbors, group


def open_field_zone(smooth, roi=None, center_frac=0.5, *, visible=None):
    """Compute center-zone rectangle [x0, y0, x1, y1] and per-frame center occupancy."""
    if visible is None:
        visible = np.isfinite(smooth).all(axis=-1)
    frac = float(np.clip(center_frac, 0.1, 0.9))
    if roi is not None and len(roi) == 4 and roi[2] > 0 and roi[3] > 0:
        rx, ry, rw, rh = map(float, roi)
    else:
        points = smooth[visible]
        if not len(points):
            return None, visible.copy()
        lo, hi = points.min(axis=0), points.max(axis=0)
        rx, ry = float(lo[0]), float(lo[1])
        rw, rh = max(1.0, float(hi[0] - lo[0])), max(1.0, float(hi[1] - lo[1]))
    mx = 0.5 * (1.0 - frac) * rw
    my = 0.5 * (1.0 - frac) * rh
    x0, y0, x1, y1 = rx + mx, ry + my, rx + rw - mx, ry + rh - my
    in_center = (
        visible
        & (smooth[..., 0] >= x0)
        & (smooth[..., 0] <= x1)
        & (smooth[..., 1] >= y0)
        & (smooth[..., 1] <= y1)
    )
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)], in_center


def center_entries(inside, visible, hold):
    """Require stable occupancy on both sides of an observed crossing."""
    outside = False
    count = 0
    for a, b, zone in runs(np.where(visible, inside, -1)):
        if zone < 0:
            outside = False
        elif b - a >= hold:
            if outside and zone:
                count += 1
            outside = not zone
    return count


def analyze(pos, fps, uncertain, length=36, *, roi=None, cm_per_px=None, center_frac=0.5, sizes=None):
    frames, n, _ = pos.shape
    hold = max(1, round(.2*fps))
    smooth, path, v, visible = motion(pos, sizes, fps, length, hold)
    uncertain = np.asarray(uncertain, dtype=bool)
    state = np.stack([gait(s, length, hold) for s in v.T], axis=1)
    events = []
    names = mouse_ids(n)

    def event(kind, ids, a, b, value):
        review = uncertain[a:b, list(ids)].any(axis=1).sum()
        events.append(dict(kind=kind, ids=pair_tag(names, ids), members=list(ids), start=a,
                           stop=b, review_frames=int(review), value=round(float(value),2)))

    for i in range(n):
        for a,b,s in runs(state[:,i]):
            if s != UNKNOWN:
                event(STATES[s], (i,), a,b, v[a:b,i].mean())
    x, y = smooth.T
    for i,j in combinations(range(n),2):
        both = visible[:,i] & visible[:,j]
        d2 = (x[i]-x[j])**2 + (y[i]-y[j])**2
        for a,b,near in runs(both & (d2 <= length**2)):
            if near and b-a >= hold:
                event('near', (i,j), a,b, np.sqrt(d2[a:b].min()))
                movement = approach(smooth[:,i], smooth[:,j], a, fps, length, both)
                if movement:
                    first, left, right = movement
                    flags = uncertain[first:a+1,[i,j]].any(axis=1)
                    events[-1].update(approach_start=first, closing=round(left+right,2),
                                      first_px=round(left,2), second_px=round(right,2),
                                      approach_review=int(flags.sum()))
    neighbors, group = proximity(events, visible, names)
    zone_rect, in_center = open_field_zone(smooth, roi=roi, center_frac=center_frac, visible=visible)
    scale_cm = float(cm_per_px) if (cm_per_px is not None and cm_per_px > 0) else None
    entry_hold = max(1, min(3, round(0.1 * fps)))
    summary = []
    for i in range(n):
        seen = visible[:, i]
        count = int(seen.sum())
        steps = int((seen[1:] & seen[:-1]).sum())
        c_frames = int(in_center[:, i].sum())
        dist_px = float(path[-1, i]) if steps else None
        mean_v = dist_px * fps / steps if steps else None
        max_v = float(np.nanmax(v[:, i])) if steps else None
        near_f = int((group[:, i] > 1).sum())
        summary.append(
            dict(
                id=names[i],
                distance_px=round(dist_px, 2) if steps else None,
                mean_speed_px_s=round(mean_v, 2) if steps else None,
                max_speed_px_s=round(max_v, 2) if steps else None,
                distance_cm=round(dist_px * scale_cm, 2) if steps and scale_cm else None,
                mean_speed_cm_s=round(mean_v * scale_cm, 2) if steps and scale_cm else None,
                max_speed_cm_s=round(max_v * scale_cm, 2) if steps and scale_cm else None,
                immobile_s=round(float((state[:, i] == 0).sum()) / fps, 3),
                moving_s=round(float((state[:, i] == 1).sum()) / fps, 3),
                fast_s=round(float((state[:, i] == 2).sum()) / fps, 3),
                center_time_s=round(c_frames / fps, 3),
                center_pct=round(100.0 * c_frames / count, 2) if count else None,
                border_time_s=round((count - c_frames) / fps, 3),
                center_entries=center_entries(in_center[:, i], seen, entry_hold),
                near_time_s=round(near_f / fps, 3),
                visible_pct=round(100.0 * count / max(1, frames), 2),
                review_frames=int((uncertain[:, i] | ~seen).sum()),
            )
        )
    # Keep original tracker estimates available for visual review.
    smooth[~visible] = pos[~visible]
    return dict(
        smooth=smooth,
        path=path,
        speed=v,
        state=state,
        neighbors=neighbors,
        group=group,
        events=sorted(events, key=lambda e: e['start']),
        zone_rect=zone_rect,
        in_center=in_center,
        cm_per_px=round(scale_cm, 6) if scale_cm is not None else None,
        summary=summary,
    )
