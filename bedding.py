"""Geometric proposals for mixed coats on a small patch of dark, coarse bedding."""

import cv2 as cv
import numpy as np

import arena


def _levels(frame):
    smooth = cv.blur(frame, (5, 5))
    detail = cv.blur(cv.absdiff(smooth, frame).astype(np.float32), (9, 9))
    return smooth, detail


def _regions(smooth, detail, profile):
    region, texture, floor, threshold = profile
    # A pale coat is brighter than the bedding. Smooth dark fur suppresses
    # its high-frequency detail, even when the two have similar luminance.
    light = smooth > threshold
    dark = (smooth < floor + 5) & (detail < 5) & (detail < 0.5 * texture) & (texture >= 5)
    for mask in (light, dark):
        mask = cv.morphologyEx((mask & region).view(np.uint8), cv.MORPH_OPEN, arena.disk(7))
        labels, stats = arena.components(mask)
        order = 1 + np.argsort(-stats[1:, cv.CC_STAT_AREA])
        yield labels, order, stats[order, cv.CC_STAT_AREA]


def calibrate(sample):
    """Use evenly spaced grayscale frames at 360 px long side. Return None on weak evidence."""
    if len(sample) < 8 or min(sample.shape[1:]) < 48:
        return None
    smooth, detail = np.empty_like(sample), np.empty_like(sample, dtype=np.float32)
    for i, frame in enumerate(sample):
        smooth[i], detail[i] = _levels(frame)
    texture = arena._order_stat(detail, 75)
    # The reflection in the smooth side wall is outside the bedding hull.
    textured = cv.morphologyEx((texture > 7).view(np.uint8), cv.MORPH_OPEN, arena.disk(7))
    contours = cv.findContours(textured, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    hull = cv.convexHull(max(contours, key=cv.contourArea))
    region = cv.fillConvexPoly(np.zeros_like(textured), hull, 1)
    if not 0.05 < region.mean() < 0.35:
        return None
    inside = region > 0
    floor = float(np.median(arena._order_stat(smooth, 50)[inside]))
    contrast = float(np.percentile(smooth[:, inside], 98)) - floor
    if floor > 90 or contrast < 45 or np.median(texture[inside]) < 8:
        return None
    # Reserve space for a body to straddle the edge of the textured floor.
    region = cv.dilate(region, arena.disk(17)) > 0
    profile = region, texture, floor, floor + 0.25 * contrast
    # Retain component summaries only, not a stack of int32 label images.
    observations = [[], []]
    for frame, grain in zip(smooth, detail, strict=True):
        for coat, (labels, order, areas) in enumerate(_regions(frame, grain, profile)):
            tones = np.array([np.median(frame[labels == i]) for i in order[:64]])
            observations[coat].append((areas, tones))
    params = []
    for coat, side in enumerate(observations):
        cutoff = 0.20 * np.median([areas[0] if len(areas) else 0 for areas, _ in side])
        visible = np.array([np.count_nonzero(areas >= cutoff) for areas, _ in side])
        count = int(np.percentile(visible, 85))
        if not 0 < count <= 64 or np.mean(visible > 0) < 0.8:
            return None
        areas = [a[:count].mean() for a, _ in side if len(a) >= count and a[count - 1] >= cutoff]
        area = float(np.median(areas))
        if not 0.003 < area / inside.sum() < 0.15:
            return None
        # Validate both coat tones directly, so that a smooth portion of
        # the floor cannot stand in for a second, genuinely dark coat.
        tone = np.median(
            [
                value
                for sizes, tones in side
                for value, size in zip(tones[:count], sizes[:count], strict=True)
                if size >= cutoff
            ]
        )
        if (coat == 0 and tone <= floor + 30) or (coat == 1 and tone >= floor - 8):
            return None
        params.append((count, area))
    if sum(n for n, _ in params) <= 2:
        return None
    return profile, params


def _split(xy, weights, count):
    """Seed touching animals far apart inside thick regions, then refine their centers."""
    centers = [xy[weights.argmax()]]
    distance = np.full(len(xy), np.inf)
    for _ in range(1, count):
        distance = np.minimum(distance, np.square(xy - centers[-1]).sum(1))
        centers.append(xy[(distance * weights).argmax()])
    for _ in range(5):
        labels = np.square(xy[:, None] - centers).sum(2).argmin(1)
        mass = np.bincount(labels, weights, minlength=count).clip(1)
        centers = np.stack(
            [np.bincount(labels, weights * col, minlength=count) / mass for col in xy.T], 1
        )
    return labels


def calc(frame, profile, params):
    """Extract weighted centers, appearance and pixels for each coat group."""
    smooth, detail = _levels(frame)
    variation = cv.absdiff(frame, smooth)
    bodies = []
    for coat, (labels, order, areas) in enumerate(_regions(smooth, detail, profile)):
        count, scale = params[coat]
        keep = order[:count][areas[:count] >= 0.17 * scale]
        if not len(keep):
            continue
        lut = np.zeros(len(order) + 1, np.uint8)
        lut[keep] = 1
        mask = lut[labels]
        x, y, w, h = cv.boundingRect(mask)
        patch = mask[y : y + h, x : x + w]
        rows, cols = np.nonzero(patch)
        if len(rows) == w * h:
            weights = np.ones(len(rows), np.float32)
        else:
            weights = cv.distanceTransform(patch, cv.DIST_L2, 3)[rows, cols]
        xy = np.column_stack((x + cols, y + rows)).astype(np.int32)
        tone = smooth[xy[:, 1], xy[:, 0]]
        # A lone fragment cannot justify inventing an entire hidden group.
        count = min(count, max(len(keep), int(len(xy) / (0.4 * scale))))
        if len(keep) == count:
            groups = labels[xy[:, 1], xy[:, 0]]
        else:
            groups = _split(xy.astype(np.float32), weights, count)
            keep = range(count)
        for label in keep:
            use = groups == label
            pixels = xy[use]
            if not len(pixels):
                continue
            cx, cy = np.average(pixels, weights=weights[use], axis=0)
            roughness = float(np.mean(variation[pixels[:, 1], pixels[:, 0]]))
            bodies.append((cx, cy, len(pixels), float(np.median(tone[use])), roughness, coat, pixels))
    return bodies


def observe(gray, model):
    """Observe unordered instances. Group by coat before any identity assignment."""
    profile, params = model
    shape = gray.shape[1:]
    if profile[0].shape != shape:
        ratio = np.prod(shape) / profile[0].size
        mask = cv.resize(profile[0].view(np.uint8), shape[::-1], interpolation=cv.INTER_NEAREST)
        texture = cv.resize(profile[1], shape[::-1], interpolation=cv.INTER_AREA)
        profile = (mask > 0, texture, *profile[2:])
        params = [(n, a * ratio) for n, a in params]
    counts = [n for n, _ in params]
    length = 1.8 * np.sqrt(np.median([a for n, a in params]))
    n = sum(counts)
    dims = len(gray), n
    loc = np.full((*dims, 2), np.nan, np.float32)
    tone = np.full(dims, np.nan, np.float32)
    signature = np.full_like(tone, np.nan)
    shared = np.zeros(dims, np.uint8)
    review = np.ones(dims, bool)
    empty = np.empty((0, 2), np.int32)
    bodies = []
    for t, frame in enumerate(gray):
        row = [empty] * n
        start = [0, counts[0]]
        for x, y, size, shade, roughness, group, pixels in calc(frame, profile, params):
            j = start[group]
            start[group] += 1
            loc[t, j] = x, y
            tone[t, j] = shade
            # Similar mean luminance can hide different amounts of fur
            # texture. Use both for identity and keep the unmodified tone
            # for snout and tail measurements.
            signature[t, j] = shade - 4 * roughness
            shared[t, j] = 1
            review[t, j] = size < 0.35 * params[group][1]
            row[j] = pixels
        bodies.append(row)
    meta = dict(
        length=float(length),
        count=n,
        mode="mixed",
        tones=tone,
        signature=signature,
        mouse_shades=[50.0] * counts[0] + [-50.0] * counts[1],
    )
    # No forward/backward tracking gap was measured for these observations.
    return loc, shared, np.full(dims, np.nan, np.float32), review, bodies, meta


def _norm(x):
    return np.sqrt(np.square(x).sum(-1))


def _pair(pos, area, tone, fps, scale):
    """Solve both possible orderings along a whole sequence with a two-state dynamic program.

    Well separated views establish a relative appearance. Make switching a pair
    costly unless the alternative implies a shorter path through contact.
    """
    length = 1.8 * np.sqrt(scale)
    sep = _norm(pos[:, 0] - pos[:, 1]) / length
    small = area.min(1) / scale
    difference = tone[:, 0] - tone[:, 1]
    useful = (sep > 0.85) & (small > 0.5) & np.isfinite(difference)
    gain = max(4.0, np.median(abs(difference[useful]))) if useful.any() else 4.0
    quality = np.clip((sep - 0.45) / 0.65, 0, 1) * np.minimum(1, small)
    bias = np.nan_to_num(quality * np.clip(difference / gain, -1, 1)) / max(1.0, fps)
    direct = _norm(pos[1:] - pos[:-1])
    reverse = _norm(pos[1:] - pos[:-1, ::-1])
    switch = (np.nan_to_num(reverse, nan=length).sum(1) - np.nan_to_num(direct, nan=length).sum(1)) / length
    # Store only the best predecessor of each state, then trace back.
    trace = np.empty((len(pos), 2), np.uint8)
    margin = bias[0]
    for t, (cost, appearance) in enumerate(zip(switch, bias[1:], strict=True), 1):
        trace[t, 0] = margin < -cost
        trace[t, 1] = margin < cost
        margin = max(margin, -cost) - max(0.0, margin - cost) + appearance
    swap = np.zeros(len(pos), np.uint8)
    swap[-1] = margin < 0
    for i in range(len(pos) - 1, 0, -1):
        swap[i - 1] = trace[i, swap[i]]
    return swap.astype(bool)


def link(model, fps, tones, pos, boxes, *aligned):
    """Relink before temporal pose filtering. No pixel data need to cross a chunk boundary."""
    from tracker import linear_sum_assignment

    first = 0
    for count, _ in model[1]:
        sl = slice(first, first + count)
        if count == 2:
            area = boxes[:, sl, 4]
            scale = np.nanmedian(area) if np.isfinite(area).any() else 1.0
            swap = _pair(pos[:, sl], area, tones[:, sl], fps, scale)
            for array in (pos, boxes, *aligned):
                array[swap, sl] = array[swap, sl][:, ::-1]
        elif count > 2:
            for t in range(1, len(pos)):
                dist = _norm(pos[t - 1, sl, None] - pos[t, None, sl])
                _, order = linear_sum_assignment(np.nan_to_num(dist, nan=1e5))
                for array in (pos, boxes, *aligned):
                    array[t, sl] = array[t, sl][order]
        first += count
