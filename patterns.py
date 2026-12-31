"""Motion motifs from short, uninterrupted body pose windows."""

import numpy as np
from behavior import runs

from pose import angle, describe, direction, geometry, wrap

# Coordinate-wise medians fitted on USSOFT1_10. The names describe the prototypes.
MOTIFS = ("quiet", "length_change", "travel", "turn", "adjust")
PROTOTYPES = np.array(
    [
        [0.2855, 0.2694, 0.2455, 0.1611],
        [1.1075, 1.1372, 0.8445, 0.2105],
        [1.6390, 0.3689, 0.2161, 0.0927],
        [0.9183, 1.3375, 0.2223, 0.2890],
        [0.4107, 0.7580, 0.2831, 0.2398],
    ]
)


def encode(windows):
    displacement, turn, stretch, bend = np.abs(windows).T
    return np.column_stack(
        [
            np.log1p(5 * displacement),
            np.log1p(turn / 15),
            np.minimum(stretch * 4, 1.6),
            np.minimum(bend / 40, 1.4),
        ]
    )


def classify(windows):
    """Minimum-cost sequence. Never smooth across a missing window."""
    label = np.full(len(windows), -1, dtype=int)
    if not len(windows):
        return label
    switch = 0.22 * (1 - np.eye(len(MOTIFS)))
    for a, b, ok in runs(np.isfinite(windows).all(1)):
        if not ok:
            continue
        x = encode(windows[a:b])
        loss = ((x[:, None] - PROTOTYPES) ** 2).sum(2)
        prev = np.zeros(loss.shape, np.uint8)
        for t in range(1, b - a):
            cost = loss[t - 1, :, None] + switch
            prev[t] = cost.argmin(0)
            loss[t] += cost.min(0)
        j = loss[-1].argmin()
        for t in range(b - a - 1, -1, -1):
            label[t + a] = j
            j = prev[t, j]
    return label


def turns(heading, centers, fps, scale):
    """Find mostly one-way turns of at least 60 degrees within 1.2 seconds."""
    first = max(1, round(0.4 * fps))
    last = min(len(heading) - 1, round(1.2 * fps))
    if last < first:
        return
    step = wrap(np.diff(heading))
    smooth = abs(step) <= 60
    step = np.where(smooth, step, 0.0)
    net = np.r_[0.0, np.cumsum(step)]
    if np.ptp(net) < 60:
        return
    total = np.r_[0.0, np.cumsum(abs(step))]
    breaks = np.r_[0, np.cumsum(~smooth)]
    candidates = []
    for lag in range(first, last + 1):
        yaw = abs(net[lag:] - net[:-lag])
        valid = (breaks[lag:] == breaks[:-lag]) & (yaw >= 60) & (yaw >= 0.65 * (total[lag:] - total[:-lag]))
        starts = np.flatnonzero(valid)
        if len(starts):
            candidates.append(np.stack([starts, starts + lag]))
    if not candidates:
        return
    # Sort compact intervals by absolute turn, then latest start and end.
    a, b = np.concatenate(candidates, axis=1)
    order = np.lexsort((b, a, abs(net[b] - net[a])))[::-1]
    # A busy frame excludes every overlapping interval. The mark array
    # avoids repeatedly copying the unscheduled candidates for long videos.
    busy = np.zeros(len(heading), bool)
    for j in order:
        i, z = int(a[j]), int(b[j])
        if busy[i] or busy[z] or busy[i:z + 1].any():
            continue
        busy[i:z + 1] = True
        yaw = net[z] - net[i]
        distance = np.linalg.norm(centers[z] - centers[i]) / scale
        yield {"start": i, "stop": z + 1, "turn": round(float(yaw), 1), "shift": round(float(distance), 2)}


def observe(gray, bodies, shared, review, mouse_light=None, *, dtype=np.float64, centers=None, calibration=None):
    """Extract the only pose measurements that need pixels, frame by frame."""
    shape = np.full((*shared.shape, 3, 2), np.nan, dtype=dtype)
    if calibration is not None:
        import radial_pose
        return shape, radial_pose.observe(gray, centers, shared, mouse_light, calibration)
    cues = np.zeros((*shared.shape, 5), dtype=dtype)
    for t, (im, row) in enumerate(zip(gray, bodies, strict=True)):
        for i, pts in enumerate(row):
            if not 1 <= shared[t, i] <= 2 or review[t, i] or len(pts) < 30:
                continue
            light = mouse_light is not None and mouse_light[i]
            shape[t, i], cues[t, i] = geometry(im, pts, run_tail=shared[t, i] == 1, light=light)
    return shape, cues


def posture(gray, bodies, pos, shared, review, fps, origin, mouse_light=None, calibration=None):
    shape, cues = observe(gray, bodies, shared, review, mouse_light, centers=pos, calibration=calibration)
    length = calibration[0] if calibration is not None else None
    return resolve(shape, cues, pos, shared, review, fps, origin, length)


def resolve(shape, cues, pos, shared, review, fps, origin, radial_length=None):
    """Resolve orientation and time windows after joining all chunks.

    Consume the unordered shape buffer in place. A tracking chunk boundary
    carries no biological meaning and must not create a new posture bout.
    """
    grid = shared.shape
    n_mice = grid[1]
    result = {
        "line": shape,
        "quality": np.empty(grid, np.uint8),
        "span": np.empty(grid, shape.dtype),
        "axis": np.empty(grid, shape.dtype),
        "heading": np.empty(grid, shape.dtype),
        "bend": np.empty(grid, shape.dtype),
        "window": np.empty((*grid, 4), shape.dtype),
        "motif": np.empty(grid, np.int8),
    }
    bouts, rotations = [], []
    for i in range(n_mice):
        if radial_length is None:
            line, q = direction(shape[:, i], cues[:, i], pos[:, i], fps, shared[:, i], review[:, i])
        else:
            import radial_pose
            line, q = radial_pose.resolve(cues[:, i], pos[:, i], shared[:, i], review[:, i], fps, radial_length)
        span, hd, bend, win = describe(line, q, pos[:, i], fps)
        motif = classify(win)
        axis = angle(line[:, 0] - line[:, 2]) % 180
        result["line"][:, i] = line + origin
        result["quality"][:, i] = q
        result["span"][:, i] = span
        result["axis"][:, i] = axis
        result["heading"][:, i] = hd
        result["bend"][:, i] = bend
        result["window"][:, i] = win
        result["motif"][:, i] = motif
        for a, b, j in runs(motif):
            if j >= 0:
                bouts.append({"mouse": i, "start": a, "stop": b, "motif": int(j)})
        if (q == 2).any():
            scale = np.median(span[q == 2])
            for event in turns(hd, pos[:, i], fps, scale):
                rotations.append(dict(mouse=i, **event))
    result["bouts"] = sorted(bouts, key=lambda e: e["start"])
    result["rotations"] = sorted(rotations, key=lambda e: e["start"])
    return result
