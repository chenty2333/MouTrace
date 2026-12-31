"""Endpoint cues for small, isolated animals on a light floor."""

import cv2 as cv
import numpy as np


def _samples():
    # Distances along and across the outward normal, normalized by silhouette area.
    section = np.stack(np.meshgrid([-21, -13, -7, -3, 1, 5], [0, 4, -4, 8, -8]), -1)
    a = np.linspace(-1.75, 1.75, 15)
    forward = np.column_stack([np.cos(a), np.sin(a)])
    normal = np.column_stack([-np.sin(a), np.cos(a)])
    rays = (
        forward[:, None] * np.array([3, 6, 10, 14, 19])[:, None]
        + normal[None, :, None] * np.array([0, 4, -4])[:, None, None, None]
    )
    return np.vstack([section.reshape(-1, 2), rays.reshape(-1, 2)]).astype(np.float32)


_OFFSETS = _samples()


def _contour(image, pts, center, scale, dark_margin):
    # Restore fine structures removed by opening the segmented mask.
    origin = center - 64 * scale
    affine = np.float32([[scale, 0, origin[0]], [0, scale, origin[1]]])
    patch = cv.warpAffine(
        image,
        affine,
        (129, 129),
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_REPLICATE,
    )
    px = pts[::8]
    coat = cv.mean(image[px[:, 1], px[:, 0]])[0]
    pale = coat > 90
    if pale:
        # A pale coat is darker at its perimeter. Only trust contrast inside
        # the bright floor, since the walls and their shadows have similar gray.
        small = cv.resize(image, (120, 120))

        def extent(axis, bias):
            grad = np.diff(cv.reduce(small, axis, cv.REDUCE_AVG, dtype=cv.CV_32F).ravel())
            k = len(grad) // 5
            unit = image.shape[1 - axis] / 120
            return max(0, round((unit * (grad[:k].argmax() + 1) - bias) / scale)), round(
                (unit * (len(grad) - grad[: -k - 1 : -1].argmin()) - bias) / scale
            )

        l, r = extent(0, origin[0])
        t, b = extent(1, origin[1])
        if r <= l or b <= t:
            return
        roi = patch[t:b, l:r]
        if not roi.size:
            return
        hist = cv.calcHist([roi], [0], None, [256], [0, 256]).ravel().cumsum()
        floor = int(hist.searchsorted(0.84 * roi.size))
        dark = np.zeros_like(patch)
        dark[t:b, l:r] = cv.multiply(cv.subtract(floor - 6, roi), 255 / 66)
    else:
        dark = cv.multiply(cv.subtract(coat + dark_margin, patch), 255 / 57)
    soft = cv.blur(cv.blur(dark, (7, 7)), (5, 5))
    mask = cv.threshold(soft, 135, 255, cv.THRESH_BINARY)[1]
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
    if not contours:
        return

    def weight(c):
        dist = max(0.0, -cv.pointPolygonTest(c, (64, 64), True))
        return min(1800.0, cv.contourArea(c)) / (1 + 0.012 * dist * dist)

    c = max(contours, key=weight)
    if len(c) < 30 or len(c) > 600:
        return
    return dark, c[:, 0].astype(np.float32), origin, pale


def profile(image, pts, *, outline=None, dark_margin=55):
    # A well-resolved silhouette can use the existing body-axis estimator.
    if len(pts) < 30 or (outline is None and len(pts) >= 40**2):
        return
    mean, axes, var = cv.PCACompute2(pts[::3].astype(np.float32), None)
    # The patch always depicts the same foreground area. All distances,
    # including the final offsets and the pair prior, use these units.
    scale = (len(pts) / 850.0) ** 0.5
    view = _contour(image, pts, mean[0], scale, dark_margin) if outline is None else outline
    if view is None:
        return
    dark, c, origin, pale = view
    # Chords across 12 boundary pixels give stable local normals.
    wrap = np.vstack([c[-6:], c, c[:6]])
    d = (wrap[:-12:2] - wrap[12::2])[:, ::-1] * np.float32([1, -1])
    d /= np.maximum(np.sqrt((d * d).sum(1, keepdims=True)), 1)
    c = c[::2]
    side = d[:, ::-1] * np.float32([-1, 1])
    query = _OFFSETS @ np.stack([d, side], 1) + c[:, None]
    section = cv.remap(dark, query[:, :30], None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    query *= scale
    query += origin
    c = c * scale + origin
    raw = cv.remap(image, query, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype(
        np.float32
    )

    # Whole-body cues. A filled ellipse has radius two in principal coordinates.
    rel = c - mean
    radial = (rel * d).sum(1) / (np.sqrt((rel * rel).sum(1)) + 0.1)
    major, minor = np.maximum(2.0, np.sqrt(var[:, 0].clip(0)))
    u, v = (rel @ axes.T).T
    u /= major
    v /= minor
    axial = np.minimum(3, np.abs(u)) * min(1.0, major / minor - 1.0)
    ellipse_error = np.minimum(2, np.abs(np.sqrt(u * u + v * v) - 1.9))

    # Five parallel strips measure the neck, muzzle taper and body edge.
    core, l, r, a, b = section.astype(np.float32).reshape(-1, 5, 6).transpose(1, 0, 2) * (1 / 255)
    inner = (l + r) * 0.5
    outer = (a + b) * 0.5
    tissue = (core[:, 0] + core[:, 1] + core[:, 2] + inner[:, 1] + outer[:, 1]) * 0.2
    edge = core[:, 3] - core[:, 5]
    thin = (inner[:, 2] + inner[:, 3]) * 0.5
    wide = (outer[:, 2] + outer[:, 3]) * 0.5
    asym = np.abs(a[:, 1:4] - b[:, 1:4]).mean(1)
    contrast = (raw[:, 5] - raw[:, 3]) * (1 / 120)
    pigment = (raw[:, 2:4] - np.minimum(raw[:, 8:10], raw[:, 14:16])).mean(1) * (1 / 80)

    # Ridge contrast must be positive on both sides of the appendage.
    mid, left, right = raw[:, 30:].reshape(len(c), 3, -1, 5).transpose(1, 0, 2, 3)
    ridge = np.clip((np.minimum(left, right) - mid) * (1 / 95), 0, 1)
    near = (ridge[:, :, 0] + ridge[:, :, 1]).max(1) * 0.5
    far = (ridge[:, :, 2] + ridge[:, :, 3] + ridge[:, :, 4]).max(1) * (1 / 3)
    cues = np.column_stack(
        [
            radial,
            axial,
            ellipse_error,
            tissue,
            edge,
            thin,
            wide,
            outer[:, 4],
            near,
            far,
            contrast,
            asym,
            pigment,
        ]
    )
    return c, d, cues, pale, scale


def _peaks(view, weights):
    c, d, h, _, scale = view
    scores = h @ weights
    smooth = cv.copyMakeBorder(scores, 4, 4, 0, 0, cv.BORDER_WRAP)
    scores = cv.GaussianBlur(smooth, (1, 9), 1.3)[4:-4]
    x, y = c.T
    span = cv.magnitude(x[:, None] - x, y[:, None] - y)
    joint = scores[:, 0, None] + scores[:, 1] + 4 * np.minimum(1, span / (52 * scale))
    i, j = divmod(int(joint.argmax()), len(c))
    # Subpixel mean near each selected peak, with no averaging between modes.
    radius2 = ((c[:, None] - c[[i, j]]) ** 2).sum(-1)
    logits = scores - radius2 / (2 * (4 * scale) ** 2)
    w = np.exp(logits - logits.max(0))
    w /= w.sum(0)
    return w.T @ c, w.T @ d, w.T @ h


# Displacement along the contour normal in the same normalized patch units.
# Columns are intercept, pale coat, tissue, edge, outer width and asymmetry.
OFFSETS = np.float32(
    [
        [0.25, -1.73, -6.49, 6.93, -7.18, 2.72],
        [2.06, -4.91, -6.23, 4.65, -4.58, 3.03],
    ]
)


# Without a fitted local offset, only account for the visible rim of a pale coat.
RIM = np.float32([[1, -2, 0, 0, 0, 0], [0, -4, 0, 0, 0, 0]])


# Sample three cross-sections of the predicted snout / tail junction.
# Columns are normal (positive outwards), tangent (left and right).
_TIP_GRID = np.float32(
    [
        [-2, 0],
        [-2, 2],
        [-2, -2],
        [1, 2],
        [1, -2],
        [-5, 5],
        [-5, -5],
        [-2, 5],
        [-2, -5],
        [1, 5],
        [1, -5],
    ]
)
RADIAL = np.float32([[0.23, 0.51, 0.38, -3.25, 2.84, -2.82], [0.89, -2.31, 3.15, -1.61, 0.43, -1.84]])
LATERAL = np.float32([[-2.61, -1.52, 0.06, -1.15], [-2.70, -1.20, -0.90, -0.47]])


def tip_field(gray, ends, normals, local, pale, scale):
    normal = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 0.1)
    tangent = normal[:, ::-1] * np.float32([-1, 1])
    axes = np.stack([normal, tangent], 1)
    query = _TIP_GRID @ axes * scale + ends[:, None]
    center, a, b, c, d, e, f, g, h, i, j = (
        cv.remap(gray, query, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype(np.float32).T
        / 128.0
    )
    radial = np.float32([[1, 1], [pale, pale], center, (c + d) * 0.5, (i + j) * 0.5, local[:, 6]]).T
    lateral = np.stack([a - b, c - d, e - f, g - h], 1)
    return axes, radial, lateral


def _correct_tip(gray, ends, normals, local, pale, scale):
    axes, x, y = tip_field(gray, ends, normals, local, pale, scale)
    delta = np.stack([(x * RADIAL).sum(1), (y * LATERAL).sum(1)], 1)
    return ends + scale * (axes * delta[:, :, None]).sum(1)


def locate(view, weights, offsets=OFFSETS, *, image=None):
    points, normal, local = _peaks(view, weights)
    pale, scale = view[-2:]
    offset = offsets[:, 0] + offsets[:, 1] * pale
    offset += (offsets[:, 2:] * local[:, (3, 4, 7, 11)]).sum(1)
    ends = points + scale * normal * offset[:, None]
    if image is None:
        return ends
    return _correct_tip(image, ends, normal, local, pale, scale)


# Conditional linear scores, fitted once on the OFA training scenes.
# Columns are ordered as in profile(). Rows correspond to the snout and tail base.
WEIGHTS = np.float32(
    [
        [
            0.9749,
            2.0245,
            -0.8247,
            1.5757,
            1.4862,
            2.1651,
            -5.1620,
            1.3033,
            -0.6927,
            -2.5577,
            0.8266,
            0.1608,
            0.1886,
        ],
        [
            0.0168,
            1.5473,
            -1.1621,
            4.8387,
            0.6485,
            1.8994,
            -0.2436,
            1.2057,
            2.4766,
            3.1411,
            -0.2394,
            0.9121,
            0.5399,
        ],
    ]
).T
