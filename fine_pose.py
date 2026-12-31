"""Local nose and tail-root correction for directed high-resolution silhouettes."""

import cv2 as cv
import numpy as np

_GRID = np.float32(np.stack(np.meshgrid(np.arange(-20, 21), np.arange(-20, 21)), -1))
_STEPS = _GRID[11:30, 11:30].reshape(-1, 2)
_R2 = (_STEPS * _STEPS).sum(1)

# Fit on the three development mice only. Column order follows evidence().
_WEIGHTS = (
    np.float32([4.903, 3.732, -3.596, -1.125, -0.017]),
    np.float32([12.609, 6.154, 3.870, 1.191, -10.382, -0.072]),
)


def evidence(gray, pts, ends):
    # Work in normalized pixels as in profile_pose. Each endpoint points outwards.
    px = pts[::10]
    scale = (len(pts) / 850.0) ** 0.5
    d = ends - px.mean(0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1)
    axes = np.float32(np.stack([d, d[:, ::-1] * [-1, 1]], 1) * scale)
    q = _GRID.reshape(-1, 2) @ axes + np.float32(ends)[:, None]
    patches = cv.remap(gray, q, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).reshape(2, 41, 41)
    shade = cv.mean(gray[px[:, 1], px[:, 0]])[0]
    floor = np.partition(patches.reshape(2, -1), 1200, axis=1)[:, 1200].astype(np.float32)
    raw = np.clip(
        (patches.astype(np.float32) - shade) / np.maximum(floor[:, None, None] - shade, 30), 0, 1
    )
    z = np.stack([cv.GaussianBlur(a, (7, 7), 1.2) for a in raw])

    def s(x, y=0):
        return z[:, 11 + y : 30 + y, 11 + x : 30 + x].reshape(2, -1)

    edge = s(2) - s(-2)
    sides = np.minimum(s(0, -4), s(0, 4))
    left, right = s(-2, -4), s(-2, 4)
    ridge = np.minimum(s(3, -4), s(3, 4)) - s(3)
    # A dark muzzle ends abruptly between light flanks. A tail continues
    # beyond the body edge as a narrow ridge. Penalize large shifts.
    head = np.stack([edge[0], sides[0], s(-4)[0], s(0)[0], _R2], 1)
    tail = np.stack([edge[1], sides[1], abs(left[1] - right[1]), ridge[1], s(5)[1], _R2], 1)
    # Avoid chasing a wall or a shadow. On short, curled silhouettes
    # the radial direction is too uncertain to refine the snout.
    reliable = floor - shade > 35
    reliable[0] &= np.linalg.norm(ends[0] - ends[1]) > 48 * scale
    return (head, tail), axes, reliable, scale


def locate(ends, evidence, weights):
    features, axes, reliable, _ = evidence
    logits = np.array([f @ w for f, w in zip(features, weights)])
    m = np.exp(logits - logits.max(1, keepdims=True))
    m /= m.sum(1, keepdims=True)
    delta = ((m @ _STEPS)[:, None, :] @ axes)[:, 0]
    return ends + delta * reliable[:, None]


def refine(gray, pts, ends):
    """Refine only directed endpoints from a large single-body silhouette."""
    if len(pts) < 1600 or not np.isfinite(ends).all():
        return ends
    return locate(ends, evidence(gray, pts, ends), _WEIGHTS)
