"""Track the head and tail of two differently colored mice on textured bedding.

A dark coat may be darker than a bright floor, and a pale coat can be almost
invisible against it. Sample rays around each tracked body. The two endpoint
directions are coupled by a soft separation prior and diffuse over time.
"""

import cv2 as cv
import numpy as np

# Half-integer scores fitted to MARS pose estimates from four development clips.
# Dark, pale on a darker floor, pale on bright bedding. Each has snout and base.
WEIGHTS = (
    np.float32(
        [
            [
                [5, -3, 7, 2, -2, -1, 3, 5, 4, 4, 4, 2, 2, 4],
                [-1, -2, 10, 3, 0, -4, -1, 4, 3, 5, 2, -2, 4, -3],
            ],
            [
                [4, -4, -2, -6, -11, 2, 1, 0, 2, 0, 0, 0, 0, 0],
                [3, -2, -2, -6, -4, 0, 1, -2, 0, 1, 4, 1, 12, -14],
            ],
            [
                [5, -3, 4, -3, -6, -1, 4, 4, 6, 1, 0, 0, 8, -11],
                [0, -4, 1, -5, -6, 4, -2, 1, 1, 7, 7, 3, 4, -18],
            ],
        ]
    ).transpose(0, 2, 1)
    * 0.5
)
A = 48
_ANGLES = np.arange(A, dtype=np.float32) * np.float32(2 * np.pi / A)
_RAYS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))
_GRID = _RAYS[:, None] * np.arange(-2, 23, dtype=np.float32)[:, None] / 20
_RADIUS = np.arange(5, 16, dtype=np.float32) / 20
_COS = np.cos(_ANGLES[:, None] - _ANGLES)
_PAIR = np.exp(1.32 * np.minimum(0, -_COS - 0.55))


def calibration(meta):
    """Use only with two distinguishable coat tones and a measured bedding texture."""
    if meta["count"] == 2 and meta["mode"] == "mixed":
        model = meta.get("_params", {}).get("texture")
        if model and model["span"] > 45 and meta["length"] >= 24:
            length = meta["length"]
            if not model["bright_floor"]:
                # A dark head mount can break off from the torso. Use
                # projected area to put a lower bound on anatomical length.
                length = max(length, 2.2 * np.sqrt(meta["single_area"]))
            return length, model["center"], model["span"], model["bright_floor"]
    return None


def features(frame, grain, center, length, light):
    """Fourteen interpretable measurements at each possible endpoint."""
    xy = np.float32(center) + np.float32(length) * _GRID

    def sample(im):
        return cv.remap(im, xy, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype(np.float32)

    g = sample(frame)
    ink = (148 - g) / 92
    left, right = np.roll(ink, 2, 0), np.roll(ink, -2, 0)
    side = (left + right) * 0.5
    broad = (np.roll(ink, -4, 0) + np.roll(ink, 4, 0)) * 0.5
    shade = (ink + 2 * side + broad) * 0.25
    slope = ink[:, 6:17] - ink[:, 8:19]
    # A narrow stripe must contrast against both flanks and continue outwards.
    ridge = ink - np.maximum(left, right)
    stem = (ridge[:, 8:19] + ridge[:, 10:21] + ridge[:, 12:23]) / 3
    coat = np.maximum(0, 1 - ((g - (128 if light else 48)) / 70) ** 2)

    def triple(x):
        return (x + np.roll(x, 2, 0) + np.roll(x, -2, 0)) / 3

    foreground = triple(coat)
    texture = triple(sample(grain) * 0.1)
    r = np.broadcast_to((_RADIUS - 0.5) * 5, (A, 11))
    return np.stack(
        [
            r,
            r * r,  # reach relative to half body length
            ink[:, 6:17],
            ink[:, 4:15],
            ink[:, 2:13],
            broad[:, 6:17],
            abs(slope),
            shade[:, 5:16] - shade[:, 10:21],
            abs(ink[:, 4:15] - side[:, 6:17]),
            stem,
            abs(stem),  # contrast and polarity of a thin tail
            foreground[:, 9:20],
            foreground[:, 3:14],
            texture[:, 4:15],
        ],
        axis=-1,
    )


def exposure_table(level, span):
    return np.clip(np.rint((np.arange(256) - level) * (84 / span) + 100), 0, 255).astype(np.uint8)


def normalize(image, table):
    frame = cv.LUT(image, table)
    return frame, cv.blur(cv.absdiff(frame, cv.blur(frame, (3, 3))), (3, 3))


def _encode(dst, scores, sigma, precision):
    # Angle likelihood at the best radius, plus a local mean radius. Keeping
    # these as uint8 avoids storing every radial hypothesis through a movie.
    peak = scores.max(axis=1)
    delta = _RADIUS[None, :, None] - _RADIUS[scores.argmax(1)][:, None, :]
    z = np.exp(scores - peak[:, None] - delta**2 / (2 * sigma**2))
    radius = (_RADIUS[None, :, None] * z).sum(1) / z.sum(1)
    dst[:, :, 0] = np.rint(np.minimum(255, (peak.max(0) - peak) * precision))
    dst[:, :, 1] = np.rint((radius - 0.25) * 510).clip(0, 255)


def observe(gray, centers, shared, lights, calibration):
    """Keep one log likelihood and one radius per ray and endpoint, 192 bytes per mouse."""
    length, level, span, bright_floor = calibration
    lut = exposure_table(level, span)
    evidence = np.zeros((*shared.shape, A, 2, 2), np.uint8)
    for t, image in enumerate(gray):
        frame, grain = normalize(image, lut)
        for j, center in enumerate(centers[t]):
            if not shared[t, j] or not np.isfinite(center).all():
                continue
            x = features(frame, grain, center, length, lights[j])
            index = (1 + int(bright_floor)) if lights[j] else 0
            scores = (x.reshape(-1, 14) @ WEIGHTS[index]).reshape(A, 11, 2)
            _encode(evidence[t, j], scores, 0.13, 8)
    return evidence


# Fitted to the first 800 frames of one proofread development clip.
BED_WEIGHTS = (
    np.float32(
        [
            [7, -2, 5, 1, 5, -1, -1, 0, 5, 4, -3],
            [6, -1, 12, 6, 3, -9, 3, 1, 0, -1, -5],
        ]
    ).T
    * 0.5
)
_REACH = np.broadcast_to((_RADIUS - 0.5) * 5, (A, 11))


def bedding_length(model, image_shape):
    """Use the less eroded of the two silhouettes to estimate body length."""
    profile, params = model
    ratio = np.prod(image_shape) / profile[0].size
    return float(1.8 * np.sqrt(max(area for _, area in params) * ratio))


def _mean(x):
    return (np.roll(x, 2, 0) + x + np.roll(x, -2, 0)) / 3


def _bed_features(frame, mask, xy, tone, light):
    smooth, grain, change = frame

    def sample(img):
        return cv.remap(img, xy, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype(
            np.float32
        )

    g = sample(smooth)
    core = _mean(sample(mask) / 255)
    # Similarity to this detection's median tone and the width of that patch.
    coat = 1 - np.minimum(abs(g - tone) / (80 if light else 19), 1)
    rough = _mean(sample(grain) * 0.1)
    motion = _mean(np.minimum(sample(change) / 15, 1.5))
    # A narrow tail must contrast with both flanks as it extends outwards.
    ridge = g - np.maximum(np.roll(g, 2, 0), np.roll(g, -2, 0))
    stem = (ridge[:, 8:19] + ridge[:, 10:21] + ridge[:, 12:23]) / 180
    return np.stack(
        (
            _REACH,
            _REACH * _REACH,
            core[:, 2:13],
            core[:, 5:16],
            coat[:, 5:16],
            rough[:, 4:15],
            rough[:, 8:19],
            stem,
            motion[:, 6:17],
            coat[:, 3:14],
            _mean(coat)[:, 5:16],
        ),
        axis=-1,
    )


def bedding_measurements(gray, bodies, centers, tones, lights, size, previous=None):
    """Pass the preceding block's final grayscale frame when streaming."""
    mask = np.zeros(gray.shape[1:], np.uint8)
    offset = np.float32(size) * _GRID
    for t, image in enumerate(gray):
        smooth = cv.blur(image, (3, 3))
        grain = cv.blur(cv.absdiff(image, smooth), (5, 5))
        change = cv.blur(cv.absdiff(image, previous if previous is not None else image), (5, 5))
        previous = image
        for j, pts in enumerate(bodies[t]):
            if not len(pts):
                continue
            x, y = pts.T
            mask[y, x] = 255
            xy = np.float32(centers[t, j]) + offset
            yield t, j, _bed_features((smooth, grain, change), mask, xy, tones[t, j], lights[j])
            mask[y, x] = 0


def observe_bedding(gray, bodies, centers, meta, size, previous=None):
    """Pack 192 bytes per detection before the global coat-group assignment."""
    lights = np.asarray(meta["mouse_shades"]) > 0
    evidence = np.zeros((*centers.shape[:2], A, 2, 2), np.uint8)
    for t, j, x in bedding_measurements(gray, bodies, centers, meta["tones"], lights, size, previous):
        score = x @ BED_WEIGHTS
        _encode(evidence[t, j], score, 0.10, 12)
    return evidence


def steer(evidence, centers, size):
    """After linking all chunks, lend a weak forward vote to moving heads."""
    for start in range(0, len(centers), 256):
        t = np.arange(start, min(len(centers), start + 256))
        delta = centers[np.minimum(t + 2, len(centers) - 1)] - centers[np.maximum(t - 2, 0)]
        velocity = np.nan_to_num(delta / (0.25 * size)).clip(-1, 1)
        vote = np.rint(16 * (velocity @ _RAYS.T)).astype(np.int16)
        cost = evidence[start : start + len(t), :, :, :, 0]
        for point, shift in enumerate((-vote, vote)):
            penalty = cost[..., point] + shift
            penalty -= penalty.min(axis=2, keepdims=True)
            cost[..., point] = np.minimum(255, penalty)


def _directions(evidence, valid, fps):
    """Exact two-way smoothing. Checkpoint the forward pass in bounded blocks."""
    n = len(valid)
    width = np.radians(12 * 30 / fps)
    step = (np.exp((_COS - 1) / width**2) + 0.0005).astype(np.float32)
    step /= step.sum(1, keepdims=True)
    result = np.zeros((n, 2, 2), np.float32)
    confidence = np.zeros(n, np.float32)

    def emit(a, b):
        p = np.exp(evidence[a:b, :, :, 0].astype(np.float32) * (-0.33 / 8))
        return p[:, :, 0, None] * p[:, None, :, 1] * _PAIR

    def forward(lo, block, prior):
        for j, frame in enumerate(block):
            if not valid[lo + j]:
                prior = None
                continue
            if prior is not None:
                frame *= step @ prior @ step.T
            frame /= frame.sum()
            prior = frame
        return prior

    # Replay one block at a time so peak memory is independent of the
    # number of joint angular states across the rest of a long movie.
    starts = range(0, n, 192)
    checkpoints = []
    prior = None
    for a in starts:
        checkpoints.append(prior)
        if a + 192 < n:
            prior = forward(a, emit(a, a + 192), prior)
            if prior is not None:
                prior = prior.copy()
    future = None
    for a, prior in zip(reversed(starts), reversed(checkpoints), strict=True):
        b = min(n, a + 192)
        raw = emit(a, b)
        likelihood = raw.copy()
        forward(a, likelihood, prior)
        for k in range(b - a - 1, -1, -1):
            if not valid[a + k]:
                future = None
                continue
            if future is not None:
                msg = step @ future @ step.T
                likelihood[k] *= msg
                raw[k] *= msg
                raw[k] /= raw[k].sum()
            future = raw[k]
        i, j = np.unravel_index(likelihood.reshape(b - a, -1).argmax(1), (A, A))
        marginal = np.stack((likelihood.sum(2), likelihood.sum(1)), axis=-1)
        marginal /= marginal.sum(1, keepdims=True)
        # Average only in a neighborhood of the dominant joint orientation.
        mask = np.maximum(0, _COS[:, np.column_stack((i, j))].transpose(1, 0, 2)) ** 10
        weight = marginal * mask
        confidence[a:b] = weight.sum(1).min(1)
        weight /= weight.sum(1, keepdims=True)
        radius = evidence[a:b, :, :, 1].astype(np.float32) / 510 + 0.25
        result[a:b] = (weight * radius).transpose(0, 2, 1) @ _RAYS
    return result, confidence


def resolve(evidence, centers, shared, review, fps, length):
    valid = (shared > 0) & np.isfinite(centers).all(1)
    ends, support = _directions(evidence, valid, fps)
    span = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    visible = valid & (span > 0.45)
    confident = (shared == 1) & (support > np.where(review, 0.38, 0.20))
    quality = np.where(visible, 1 + confident.astype(np.uint8), 0)
    line = np.repeat(centers[:, None], 3, axis=1)
    line[:, ::2] += ends * length
    line[~visible] = np.nan
    return line, quality
