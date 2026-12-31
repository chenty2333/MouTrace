"""Silhouette geometry in the image plane. No per-frame keypoint labels at inference."""

from math import sqrt

import cv2 as cv
import numpy as np


def _floor(gray):
    """Exclude the dark rim if all four sides of a bright rectangular floor are visible."""
    small = cv.resize(gray, (120, 120))
    mask = cv.threshold(small, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)[1]
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    largest = max(contours, key=cv.contourArea)
    area = cv.contourArea(largest)
    x, y, w, h = cv.boundingRect(largest)
    if min(x, y, 120 - x - w, 120 - y - h) < 5 or area < max(0.4 * mask.size, 0.8 * w * h):
        return None
    height, width = gray.shape
    return (
        round((x + 1) * width / 120),
        round((y + 1) * height / 120),
        round((x + w - 1) * width / 120),
        round((y + h - 1) * height / 120),
    )


def single_body(gray, *, pale_contrast=0.45):
    """Largest compact dark object in a single-mouse arena."""
    h, w = gray.shape
    box = _floor(gray)
    left, top, right, bottom = box or (0, 0, w, h)
    floor_view = gray[top:bottom, left:right]
    hist = cv.calcHist([floor_view], [0], None, [256], [0, 256]).ravel().cumsum()
    coat, floor = np.searchsorted(hist, floor_view.size * np.array([0.002 if box else 0.005, 0.5]))
    if floor - coat < 25:
        coat = np.searchsorted(hist, floor_view.size * 0.0002)
    threshold = min(coat + 15, (coat + floor) / 2)
    if box:
        if coat > 0.4 * floor:
            threshold = min(floor - 25, floor - pale_contrast * (floor - coat))
        else:
            # Dark objects elsewhere on the floor can bias the coat estimate.
            threshold = max(threshold, 0.15 * floor)
            # A dark mouse may project over the rim when standing up.
            margin = round(0.025 * min(h, w))
            left, top = left - margin, top - margin
            right, bottom = right + margin, bottom + margin
        gray = gray[top:bottom, left:right]
        h, w = gray.shape
    mask = cv.threshold(gray, float(threshold), 255, cv.THRESH_BINARY_INV)[1]
    r = max(1, round(min(h, w) * 0.004))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    contours, tree = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    best = 0.0
    candidate = None
    for index, contour in enumerate(contours):
        if tree[0, index, 3] >= 0:
            continue
        area = cv.contourArea(contour)
        if area < max(25, best) or area > 0.45 * gray.size:
            continue
        x, y, bw, bh = cv.boundingRect(contour)
        score = area * min(1, 3 * area / (bw * bh), 4 * min(bw, bh) / max(bw, bh))
        if box:
            solidity = area / max(1.0, cv.contourArea(cv.convexHull(contour)))
            score *= solidity**2
        else:
            dark = cv.threshold(gray[y : y + bh, x : x + bw], float(coat + 7), 255, cv.THRESH_BINARY_INV)[1]
            score *= min(1, cv.countNonZero(dark) / area + 0.05)
        border = not box and (x == 0 or y == 0 or x + bw == w or y + bh == h)
        if border:
            score *= 0.08
        if score > best:
            best = score
            candidate = (x, y, bw, bh, area, border, contour)
    empty = np.empty((0, 2), np.int32)
    if not candidate:
        return empty
    x, y, bw, bh, area, border, contour = candidate
    component = cv.drawContours(np.zeros((bh, bw), np.uint8), [contour], 0, 255, -1, offset=(-x, -y))
    pixels = cv.bitwise_and(component, mask[y : y + bh, x : x + bw])
    # An object connected to the wall may also contain the dark corner of the arena.
    # Separate the cores by erosion, favoring the one inside the arena.
    r = max(1, round(sqrt(area) * (0.09 if border else 0.05)))
    kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    core = cv.erode(pixels, kernel)
    parts = cv.findContours(core, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not parts:
        return empty
    if len(parts) > 1:

        def weight(part):
            px, py, pw, ph = cv.boundingRect(part)
            touch = px + x == 0 or py + y == 0 or px + x + pw == w or py + y + ph == h
            return cv.contourArea(part) * (0.1 if touch else 1.0)

        keep = cv.drawContours(np.zeros_like(core), [max(parts, key=weight)], 0, 255, -1)
        core = cv.bitwise_and(keep, core)
    if border:
        kernel = np.ones((4 * r + 1, 4 * r + 1), np.uint8)
    pixels = cv.bitwise_and(cv.dilate(core, kernel), pixels)
    body = cv.findNonZero(pixels).reshape(-1, 2)
    body[:, 0] += x + left
    body[:, 1] += y + top
    return body


# Sample both flanks of a hypothesized tail. Reject broad objects and floor edges:
# both sides must be brighter than the centerline, along much of the ray.
def _rays():
    a = np.linspace(-1.45, 1.45, 31)
    forward = np.stack([np.cos(a), np.sin(a)], axis=-1)
    side = np.stack([-np.sin(a), np.cos(a)], axis=-1)
    step = np.linspace(0.08, 0.52, 11)
    x = forward[:, None, :] * step[:, None]
    q = x[None] + side[None, :, None, :] * np.array([-0.11, 0.0, 0.11])[:, None, None, None]
    return np.stack([-q, q]).reshape(2, -1, 2).astype(np.float32)


_RAYS = _rays()


def strand(image, ends, axis, length, shade, light=False):
    """Measure the strongest narrow ridge extending beyond each end."""
    x, y = axis * length
    query = _RAYS @ np.float32([[x, y], [-y, x]])
    query += ends[:, None, :]
    samples = cv.remap(image, query.reshape(-1, 11, 2), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    if light:
        samples = 255 - samples
        shade = 255 - shade
    a, c, b = samples.reshape(2, 3, -1, 11).transpose(1, 0, 2, 3).astype(np.float32)
    bright = np.minimum(a, b)
    contrast = max(30.0, cv.mean(bright.ravel())[0] - shade)
    ridge = np.clip((bright - c) / contrast, 0, 0.6)
    # A transverse bar can look like a tail partway down a ray.
    # Bound the response by support near both ends.
    support = np.minimum(ridge[:, :, :4].sum(2), ridge[:, :, -4:].sum(2))
    return np.minimum(ridge.mean(2), support).max(1)


def _radii():
    theta = np.arange(-2, 74) * np.pi / 36
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    return np.float32(circle[:, None, :] * np.linspace(1.05, 1.95, 10)[:, None])


_RADII = _radii()


def _tail_root(image, center, axes, major, minor, line, tail, light, shade):
    """A short, round silhouette need not have its tail on the major axis."""
    query = _RADII.reshape(-1, 2) @ (axes * np.float32([[2 * major], [2 * minor]]))
    query += center
    samples = cv.remap(image, query.reshape(-1, 10, 2), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    values = samples.astype(np.float32)
    if light:
        values *= -1
        shade *= -1
    bright = np.minimum(values[:-4], values[4:])
    contrast = max(30.0, cv.mean(bright)[0] - shade)
    ridge = np.clip((bright - values[2:-2]) / contrast, 0, 0.6)
    response = np.minimum(ridge[:, :5].mean(1), ridge[:, 5:].mean(1))
    best = response.argmax()
    strength = response[best]
    if strength > max(0.18, tail.max(), response[(best + 36) % 72] + 0.12):
        endpoint = int(_RADII[best + 2, 0, 0] >= 0)
        contact = query.reshape(-1, 10, 2)[best + 2, 0]
        line[2 * endpoint] += 0.65 * (contact - line[2 * endpoint])
        tail[endpoint] = strength


def _projection(pts):
    sub = pts[:: max(1, len(pts) // 1024)]
    points = np.asarray(sub, dtype=np.float32)
    center, axes, eigen = cv.PCACompute2(points, None)
    u, v = cv.transform((points - center).reshape(-1, 1, 2), axes).reshape(-1, 2).T.copy()
    return sub, center, axes, sqrt(max(1.0, eigen[0, 0])), sqrt(max(1.0, eigen[1, 0])), u, v


def _separate_tail(pts):
    """Remove a narrow appendage if the tracker included it in the body pixels."""
    p = np.asarray(pts, dtype=np.int32)
    x, y, w, h = cv.boundingRect(p)
    if w * h > 16 * len(p):
        return pts
    r = max(2, round(sqrt(len(p)) * 0.10))
    mask = np.zeros((h, w), np.uint8)
    mask[p[:, 1] - y, p[:, 0] - x] = 1
    kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    core = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel, borderType=cv.BORDER_CONSTANT, borderValue=0)
    if cv.countNonZero(core) < 0.5 * len(p):
        return pts
    return cv.findNonZero(core).reshape(-1, 2) + np.int32([x, y])


def geometry(image, pts, run_tail=True, *, light=False):
    """Return two unordered tips flanking the centerline midpoint.

    The first three cues change sign with the axis (skew, taper, tail
    contrast difference). The last two give aspect and peak tail contrast.
    """
    if len(pts) < 30:
        return np.full((3, 2), np.nan), np.zeros(5)
    sub, center, axes, major, minor, u, v = _projection(pts)
    left, right = u.min(), u.max()
    # A uniform ellipse ends at two standard deviations from the centroid.
    # A long narrow extension can reverse both the skew and the taper cues.
    if max(-left, right) > 2.55 * major:
        sub, center, axes, major, minor, u, v = _projection(_separate_tail(pts))
        left, right = u.min(), u.max()
    axis = axes[0]
    length = max(1.0, float(right - left))
    lo = u < left + length * 0.08
    hi = u > right - length * 0.08
    section = abs(u - 0.5 * (left + right))
    middle = section < length * 0.1
    z = np.array(
        [
            [left, cv.mean(v, mask=lo.view("uint8"))[0]],
            [0.5 * (left + right), cv.mean(v, mask=middle.view("uint8"))[0]],
            [right, cv.mean(v, mask=hi.view("uint8"))[0]],
        ]
    )
    line = z @ axes + center
    aspect = major / minor
    tail_ext = tail_max = 0.0
    if run_tail and aspect > 1.20:
        px = sub[::4].astype(np.intp, copy=False)
        shade = cv.mean(image[px[:, 1], px[:, 0]])[0]
        tail = strand(image, line[::2], axis, length, shade, light)
        if aspect < 2.0 and max(tail) < 0.5:
            _tail_root(image, center, axes, major, minor, line, tail, light, shade)
        tail_ext, tail_max = float(tail[0] - tail[1]), float(tail.max())
    skew = cv.mean(u * u * u)[0] / major**3
    s_lo = cv.meanStdDev(v, mask=(u < left + 0.3 * length).view("uint8"))[1][0, 0]
    s_hi = cv.meanStdDev(v, mask=(u > right - 0.3 * length).view("uint8"))[1][0, 0]
    narrow = (s_lo - s_hi) / minor
    # The mid-body section often lies on the outside of a bend.
    # Estimate the curvature from sections either side of it, before
    # the narrowing near the tips. Move both tips towards the inside.
    inner = (section > 0.15 * length) & (section < 0.25 * length)
    if cv.countNonZero(inner.view(np.uint8)):
        shift = cv.mean(v, mask=inner.view(np.uint8))[0] - z[1, 1]
        line[::2] += axes[1] * min(0.06 * length, max(-0.06 * length, shift))
    return line, np.array([skew, narrow, tail_ext, aspect, tail_max])


# Distilled offline from DeepLabCut SuperAnimal-TopViewMouse ResNet-50 (27-keypoint
# pose teacher) across 4 real multi-lab datasets with odd-parity symmetry and
# non-negative physical monotonicity: [skew, narrow, tail_extension, motion_align].
POSE_WEIGHTS = (0.6432, 0.4557, 0.9206, 0.1641)


def _smooth(score, link, fps):
    """Signed two-way exponential vote. Zero links stop both passes."""
    decay = float(np.exp(-1.0 / max(1.0, 0.65 * fps)))
    total = score.copy()
    weight = np.ones(len(score))
    for stride in (1, -1):
        source, steps = score[::stride], link[::stride]
        values, counts = total[::stride], weight[::stride]
        s = w = 0.0
        for i, sign in enumerate(steps):
            s = (source[i] + s) * decay * sign
            w = (1.0 + w) * decay * abs(sign)
            values[i + 1] += s
            counts[i + 1] += w
    return 0.25 * score + 0.75 * total / weight


def direction(lines, features, centers, fps, shared=None, review=None, independent=False):
    """Resolve opposite ends. Quality 0 hidden, 1 axis only, 2 directed."""
    n = len(lines)
    lines = np.asarray(lines, dtype=float)
    shared = np.ones(n, int) if shared is None else np.asarray(shared)
    review = np.zeros(n, bool) if review is None else np.asarray(review, bool)
    skew, narrow, extension, aspect, _ = features.T
    axis = lines[:, 2] - lines[:, 0]
    span = np.linalg.norm(axis, axis=1)
    ok = (aspect > 1.20) & (aspect < 4.6) & ~review & (shared >= 1) & (shared <= 2) & (span > 3)
    w_skew, w_narrow, w_ext, w_mot = POSE_WEIGHTS
    score = w_skew * skew + w_narrow * narrow + w_ext * extension
    ok &= np.isfinite(score) & np.isfinite(lines).all((1, 2))
    score = np.where(ok, score, 0.0)
    if not independent and n:
        observed = span[ok & (shared == 1)]
        if len(observed):
            scale = np.median(observed)
            ok &= (span > 0.53 * scale) & (span < 1.58 * scale)
        ok &= np.isfinite(centers).all(1)
        solo = ok & (shared == 1)
        unit = axis / np.maximum(span[:, None], 0.1)
        dot = (unit[1:] * unit[:-1]).sum(1)
        linked = solo[1:] & solo[:-1] & (abs(dot) >= 0.75)
        # Clip the motion interval to the same smooth, isolated tracklet.
        t = np.arange(n)
        start = np.maximum.accumulate(np.where(np.r_[True, ~linked], t, 0))
        stop = np.minimum.accumulate(np.where(np.r_[~linked, True], t, n)[::-1])[::-1]
        shift = max(1, round(0.08 * fps))
        motion = centers[np.minimum(t + shift, stop)] - centers[np.maximum(t - shift, start)]
        advance = (motion * unit).sum(1) / np.maximum(span * 0.25, 1)
        score += w_mot * np.where(solo, np.clip(advance, -1, 1), 0.0)
        score = _smooth(score, np.where(linked, np.sign(dot), 0.0), fps)
    quality = np.where(ok, 1, 0)
    # A less elongated silhouette needs clear, concordant tail evidence.
    support = (aspect > 1.35) | ((abs(extension) > 0.22) & (extension * score > 0))
    quality[ok & (shared == 1) & (abs(score) > 0.085) & support] = 2

    directed = quality == 2
    flip = directed & (score > 0)
    line = np.where(flip[:, None, None], lines[:, ::-1], lines)
    # A bent head can present a blunt outline in projection. Continue the
    # curvature of the back, shortening the axial projection as the head
    # rotates around its base. Model the head as a 0.2 body-length link.
    chord = line[:, 0] - line[:, 2]
    offset = (line[:, 0] + line[:, 2]) * 0.5 - line[:, 1]
    offset[~directed] = 0.0
    # Small silhouettes lose outline detail. Limit curvature extrapolation,
    # and shorten the projected span for foreshortened bodies.
    resolution = np.minimum(1.0, (span / 80) ** 2)
    offset *= resolution[:, None]
    small = np.where(directed, 1 - resolution, 0.0)
    shrink = np.maximum(0, 2 - aspect) * 0.1 * small
    taper = np.where(flip, narrow, -narrow)
    gain = np.clip(1.0 - 2 * taper, 0.15, 1.35)
    transverse = np.linalg.norm(offset, axis=1) / np.maximum(span, 1)
    gain = np.minimum(gain, 0.18 / np.maximum(transverse, 0.01))
    reach = np.minimum(0.18, (gain + 0.3) * transverse)
    loss = 0.2 - np.sqrt(0.2**2 - reach**2)
    # Compensate for the small loss from opening the silhouette.
    line[:, 0] += gain[:, None] * offset + (0.03 - loss - shrink - 0.01 * small)[:, None] * chord
    line[:, 2] += 0.2 * offset - np.where(directed, 0.04 - shrink - 0.06 * small, 0.03)[:, None] * chord
    line[quality == 0] = np.nan
    return line, quality


def single_pose(gray):
    """Nose and tail base in a single independent, top-view grayscale image.

    Score local cross-sections for small silhouettes whose projected long axis
    can be ambiguous. Return missing endpoints when no direction is supported.
    """
    from profile_pose import WEIGHTS, locate, profile
    from arena_pose import arena_pose
    from fine_pose import refine

    adapted = arena_pose(gray)
    if adapted is not None:
        return adapted
    pts = single_body(gray)
    view = profile(gray, pts)
    if view is not None:
        return locate(view, WEIGHTS, image=gray)
    line, cues = geometry(gray, pts)
    directed, q = direction(line[None], cues[None], None, 0, independent=True)
    if q[0] != 2:
        return np.full((2, 2), np.nan)
    return refine(gray, pts, directed[0, ::2])


def angle(vec):
    return np.degrees(np.arctan2(vec[..., 1], vec[..., 0]))


def wrap(x):
    return (x + 180) % 360 - 180


def describe(line, quality, center, fps):
    """Symmetric 0.4 s windows, censored when the subject is not separable."""
    nose, mid, tail = line.transpose(1, 0, 2)
    span = np.linalg.norm(nose - tail, axis=1)
    heading = angle(nose - tail)
    bend = wrap(angle(nose - mid) - angle(mid - tail))
    valid = quality == 2
    heading[~valid] = bend[~valid] = np.nan
    features = np.full((len(quality), 4), np.nan)
    h = max(1, round(0.2 * fps))
    if len(line) > 2 * h and valid.any():
        scale = np.median(span[valid])
        rotation = wrap(np.diff(heading))
        smooth = np.abs(rotation) <= 60
        starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(smooth, 2 * h).all(1))
        ends = starts + 2 * h
        target = starts + h
        turns = np.r_[0.0, np.cumsum(np.where(smooth, rotation, 0.0))]
        features[target, 0] = np.linalg.norm(center[ends] - center[starts], axis=1) / scale
        features[target, 1] = turns[ends] - turns[starts]
        features[target, 2] = (span[ends] - span[starts]) / scale
        curves = np.lib.stride_tricks.sliding_window_view(abs(bend), 2 * h + 1)
        features[target, 3] = np.median(curves[starts], axis=1)
    return span, heading, bend, features
