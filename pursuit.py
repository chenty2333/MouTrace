"""Offline pursuit of one mouse by another. Delays are in 30 Hz reference frames."""

import numpy as np

from ethology import dot, norm, offset, smooth, unit


def peak(z, r):
    """Centered running maximum in linear time, independent of the radius."""
    # Each window spans one block suffix and one prefix (or a single block).
    w = 2 * r + 1
    blocks = np.pad(z, (r, r + (-len(z) - 2 * r) % w), mode="edge").reshape(-1, w)
    left = np.maximum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].ravel()
    right = np.maximum.accumulate(blocks, axis=1).ravel()
    return np.maximum(left[: len(z)], right[2 * r : 2 * r + len(z)])


def clip(z):
    return np.clip(z, 0, 1)


def inputs(a, b, fps, valid):
    """Shared body-length units. Velocities are in body lengths per second."""
    scale = (a["scale"] + b["scale"]) / 2

    def velocity(z, seconds):
        r = max(1, round(seconds * fps))
        return (offset(z, r) - offset(z, -r)) * (fps / (2 * r))

    x, y = (smooth(m["mid"] * m["scale"] / scale, round(0.03 * fps)) for m in (a, b))
    d = unit(y - x)
    u, v = velocity(x, 0.2), velocity(y, 0.2)
    along = np.minimum(dot(u, d), dot(v, d))
    run = clip((along - 1) / 1.5)
    step = clip(dot(u, a["axis"]) / 3)
    aim = clip(dot(unit(velocity(x, 0.1)), d))
    reach = clip((a["span"] - 0.8) * 3.5)
    parallel = clip((dot(a["axis"], b["axis"]) + 0.5) / 1.5)
    turn = clip(b["rot"] / 4)
    return x, y, norm(y - x), run, step, aim, reach, parallel, turn, valid


def evidence(state, fps, delays, context):
    x, y, g, run, step, aim, reach, parallel, turn, valid = state

    def frames(n):
        return max(1, round(n * fps / 30))

    def avg(z, n):
        return smooth(z, frames(n))

    t = np.arange(len(g))

    def span(z, seconds):
        # Missing context contributes zero evidence. Never inflate a short
        # burst into a long-term tendency by averaging over just that burst.
        r = round(seconds * fps)
        s = np.r_[0.0, (z * valid).cumsum()]
        return (s[np.minimum(len(z), t + r + 1)] - s[np.maximum(0, t - r)]) / (2 * r + 1)

    def arrival(n):
        # How much of the current gap will the pursuer cover towards the
        # target's current position, regardless of where the target then goes?
        return clip(1 - norm(offset(x, frames(n)) - y) / (g + 0.05))

    def trace(n):
        past = clip(1 - norm(offset(y, -frames(n)) - x) / (g + 0.05))
        return arrival(n), past

    short = trace(delays[0])
    quick = np.maximum(*short)
    matched = np.minimum(*short)
    late = np.minimum(*trace(delays[1]))
    slow = avg(late, 23)
    forward = avg(step, 5)
    opened = clip(3 * (g - 0.65))
    contact = clip(4 * (0.675 - g))
    trail = slow + 0.25 * avg(opened + matched, 5) - 0.63
    persistent = span(clip(trail), 4)

    # Center the context at 0.2 for quick minus late and 0.08 for slow.
    # With little observed time both terms then contribute little evidence.
    # A rush has to be directed. Sustained overlap also occurs in attacks.
    rush = clip(4 * (arrival(3) - 0.17)) * aim
    chase = (
        4 * peak(rush * valid, frames(150))
        + 0.75 * avg(quick, 17)
        + 0.5 * (forward + peak(quick * valid, frames(60)) - avg(contact, 5))
        + 1.5 * span(clip(1 - g) * parallel, 5)
        - 2 * persistent
        + 0.5 * span(quick - late - 0.2, 10)
    )
    # A follower retraces the path on both sides of the current frame.
    fast = clip(avg(run + quick, 17) + 0.5 * (forward - slow) - 1.12)
    follow = (
        2 * slow
        + avg(opened + 2 * matched + aim, 5)
        + avg(reach + turn, 23)
        - peak(fast * valid, frames(60))
        + 8 * (persistent - span(fast, 10) + span(slow - 0.08, context))
    )
    return chase, follow


def bouts(mask):
    """Half-open [start, stop) frame intervals."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def sustain(x, n):
    out = x.copy()
    for start, stop in bouts(x):
        if stop - start < n:
            out[start:stop] = False
    return out


# Chosen on NiftyGoldfinch train with full videos and independent 10 s clips.
# Delays at 30 Hz, follow radius in seconds, (cutoff, min frames at 30 Hz)
# for chase and follow, then the weight applied to the follow margin.
TIMING = ((10, 19), 60, 5.2, 16, 4.0, 14, 0.5)
CONTROL = ((13, 13), 60, 5.15, 16, 3.7, 20, 0.125)


def decide(raw, fps, valid, config=TIMING):
    # Require each action to last long enough first. In an overlap, compare
    # excess over threshold, giving ties to follow. A gap in validity ends a run.
    _, _, a, n, b, m, scale = config
    c, f = raw[0] - a, raw[1] - b
    chase = sustain((c >= 0) & valid, max(1, round(n * fps / 30)))
    follow = sustain((f >= 0) & valid, max(1, round(m * fps / 30)))
    return np.where(follow & (~chase | (scale * f >= c)), 2, chase.astype("u1"))


def detect(a, b, fps, valid, config=TIMING):
    """0 neither, 1 chase, 2 follow. Supply the pose quality mask separately."""
    raw = evidence(inputs(a, b, fps, valid), fps, *config[:2])
    return decide(raw, fps, valid, config)
