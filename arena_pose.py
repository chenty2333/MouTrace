"""Infer single-frame pose through repeated mesh or against a bright oblique floor."""

import cv2 as cv
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from profile_pose import WEIGHTS, locate, profile


def _gradient(lines):
    d = cv.subtract(lines[:, 2:], lines[:, :-2], dtype=cv.CV_32F)
    return np.clip(d, -22, 22, out=d)


def has_mesh(gray):
    """Test whether high-contrast wire edges repeat at a common spacing across both axes."""
    dx = _gradient(cv.resize(gray, (400, 24)))
    if cv.norm(dx, cv.NORM_L2SQR) < 64 * dx.size:
        return False
    # Look for a bright-dark alternation followed by a repeat one cell away.
    windows = sliding_window_view(dx, 15, axis=1)
    ac = np.einsum("ijk,ij->k", windows, dx[:, :-14])
    pitch = 6 + ac[6:].argmax()
    if ac[pitch] < 0.2 * ac[0] or ac[2:7].min() > -0.1 * ac[0]:
        return False
    dy = _gradient(cv.resize(gray, (24, 400)).T)
    cross = np.einsum("ij,ij->", dy[:, pitch:], dy[:, :-pitch])
    return bool(cross > 0.08 * cv.norm(dy, cv.NORM_L2SQR))


def _foreground(image):
    """Suppress both polarities of the wire grid and estimate local floor brightness."""
    kernel = np.ones((5, 5), np.uint8)
    z = cv.morphologyEx(image, cv.MORPH_OPEN, kernel)
    z = cv.morphologyEx(z, cv.MORPH_CLOSE, kernel)
    coarse = cv.resize(z, (80, 80), interpolation=cv.INTER_AREA)
    # A dark wall often covers an entire row or column. The 60th percentile
    # excludes most small objects, including the animal itself.
    by_col = np.partition(coarse, 48, axis=0)[48]
    by_row = np.partition(coarse, 48, axis=1)[:, 48, None]
    background = cv.resize(np.minimum(by_col, by_row), image.shape[::-1])
    return cv.subtract(background, z)


def _body(foreground):
    mask = cv.threshold(foreground, 55, 255, cv.THRESH_BINARY)[1]
    best = 0.0
    chosen = None
    for width in (7, 11):
        clean = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((width, width), np.uint8))
        for c in cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv.boundingRect(c)
            if min(x, y, mask.shape[1] - x - w, mask.shape[0] - y - h) <= 0:
                continue
            area = cv.contourArea(c)
            if not 120 < area < 2200:
                continue
            solidity = area / max(1.0, cv.contourArea(cv.convexHull(c)))
            score = min(1.0, area / 500, 1750 / area, 3 * min(w, h) / max(w, h)) * solidity**2
            if score > best:
                best, chosen = score, c
        if chosen is not None:
            break
    if chosen is None:
        return
    # Preserve faint detail at the tips, but stop the contour from growing
    # back into a dark wall just outside the connected component.
    x, y, w, h = cv.boundingRect(chosen)
    blob = cv.drawContours(np.zeros((h, w), np.uint8), [chosen], 0, 255, -1, offset=(-x, -y))
    pts = cv.findNonZero(blob).reshape(-1, 2) + np.int32([x, y])
    scale = np.sqrt(len(pts) / 850.0)
    origin = np.float32(np.floor(pts.mean(0) - 64 * scale))
    mat = np.float32([[scale, 0, origin[0]], [0, scale, origin[1]]])
    flags = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    depth = cv.warpAffine(foreground, mat, (129, 129), flags=flags, borderMode=cv.BORDER_REPLICATE)
    mat[:, 2] -= (x, y)
    support = cv.warpAffine(blob, mat, (129, 129), flags=flags)
    support = cv.dilate(support, np.ones((15, 15), np.uint8))
    dark = cv.min(cv.multiply(cv.subtract(depth, 30), 255 / 50), support)
    soft = cv.GaussianBlur(dark, (9, 9), 2)
    mask = cv.threshold(soft, 127, 255, cv.THRESH_BINARY)[1]
    cs = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
    if not cs:
        return
    contour = max(cs, key=cv.contourArea)
    if not 30 <= len(contour) <= 600:
        return
    return pts, (dark, contour[:, 0].astype(np.float32), origin, False)


def maze_pose(gray):
    """Return snout and tail base in the original square arena coordinates."""
    image = cv.GaussianBlur(cv.resize(gray, (400, 400), interpolation=cv.INTER_AREA), (3, 3), 0.7)
    body = _body(_foreground(image))
    if body is None:
        return np.full((2, 2), np.nan)
    pts, outline = body
    view = profile(image, pts, outline=outline)
    if view is None:
        return np.full((2, 2), np.nan)
    return (locate(view, WEIGHTS) + 0.5) * (np.array(gray.shape[::-1]) / 400) - 0.5


def floor_view(gray):
    """Look for one dominant bright floor edge surrounded by darker walls."""
    small = cv.resize(gray, (120, 120))
    _, bright = cv.threshold(small, 0, 255, cv.THRESH_OTSU)
    if not 0.2 * small.size < cv.countNonZero(bright) < 0.55 * small.size:
        return False
    edges = [cv.countNonZero(edge) for edge in (bright[0], bright[-1], bright[:, 0], bright[:, -1])]
    k = int(np.argmax(edges))
    if edges[k] < 0.7 * 120 or sum(edges) - edges[k] > 0.6 * 120:
        return False
    contours = cv.findContours(bright, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    c = max(contours, key=cv.contourArea)
    return cv.contourArea(c) > max(0.9 * cv.contourArea(cv.convexHull(c)), 0.2 * small.size)


def oblique_pose(gray):
    """Return xy endpoints when the floor can be separated, otherwise allow the usual detector."""
    if not floor_view(gray):
        return None
    h, w = gray.shape
    scale = max(w, h) / 320
    image = cv.resize(gray, (max(1, round(w / scale)), max(1, round(h / scale))))
    threshold, bright = cv.threshold(image, 0, 255, cv.THRESH_OTSU)
    contours = cv.findContours(bright, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None

    # The convex hull includes the indentation where a mouse touches the rim.
    # Wall hardware can be darker than the animal and is outside that hull.
    outline = cv.convexHull(max(contours, key=cv.contourArea))
    floor = cv.fillConvexPoly(np.zeros_like(image), outline, 255)
    light = cv.mean(image, mask=bright)[0]
    dark = cv.threshold(image, 0.35 * light, 255, cv.THRESH_BINARY_INV)[1]
    mask = cv.morphologyEx(cv.bitwise_and(dark, floor), cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    best = 0.0
    body = None
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        area = cv.contourArea(c)
        if not max(50, best) < area < 0.08 * image.size:
            continue
        _, _, bw, bh = cv.boundingRect(c)
        solidity = area / max(1.0, cv.contourArea(cv.convexHull(c)))
        score = area * solidity**2 * min(1.0, 4 * min(bw, bh) / max(bw, bh))
        if score > best:
            body, best = c, score
    if body is None:
        return None
    x, y, bw, bh = cv.boundingRect(body)
    blob = cv.drawContours(np.zeros((bh, bw), np.uint8), [body], 0, 255, -1, offset=(-x, -y))
    pts = cv.findNonZero(blob).reshape(-1, 2) + np.int32([x, y])
    # Keep a thin margin for snouts near the rim, then suppress distant wall features.
    image[cv.dilate(floor, np.ones((7, 7), np.uint8)) == 0] = round(threshold)
    image = cv.multiply(image, 255 / max(light, 1.0))
    view = profile(image, pts)
    if view is None:
        return None
    xy_scale = np.array([w, h]) / np.array(image.shape[::-1])
    return (locate(view, WEIGHTS) + 0.5) * xy_scale - 0.5


def arena_pose(gray):
    if has_mesh(gray):
        return maze_pose(gray)
    return oblique_pose(gray)
