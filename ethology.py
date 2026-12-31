"""Offline, body-length normalized descriptions from nose, trunk and tail root."""

import numpy as np


def norm(x):
    if x.dtype.kind != "f":
        return np.linalg.norm(x, axis=-1)
    return np.sqrt(dot(x, x))


def offset(x, k):
    """Look ahead k samples, repeating the nearest endpoint outside the trial."""
    out = np.empty_like(x)
    if k > 0:
        out[:-k], out[-k:] = x[k:], x[-1:]
    elif k < 0:
        out[-k:], out[:-k] = x[:k], x[:1]
    else:
        out[:] = x
    return out


def smooth(x, r):
    if not r or not len(x):
        return x
    width = 2 * r + 1
    s = np.empty((len(x) + width, *x.shape[1:]), dtype=float)
    s[: r + 1] = x[:1]
    s[r + 1 : -r] = x
    s[-r:] = x[-1:]
    s.cumsum(axis=0, out=s)
    out = s[width:] - s[:-width]
    out /= width
    return out


def dot(u, v):
    return np.einsum("...i,...i->...", u, v)


def unit(v):
    return v / np.maximum(norm(v), 1e-5)[..., None]


def motion(line, fps, scale=None):
    """Rotation invariant. Caller must supply continuous, oriented poses."""
    nose, _, base = line.transpose(1, 0, 2)
    length = norm(nose - base)
    if scale is None:
        scale = np.percentile(length, 70)
    length = length / scale
    head, center, tail = line.transpose(1, 0, 2) / scale
    h = max(1, round(0.15 * fps))

    def vel(x):
        return (offset(x, h) - offset(x, -h)) * (fps / (2 * h))

    axis = unit(head - tail)
    facing = unit(head - center)
    u = vel(center)
    front = vel(head)
    rear = vel(tail)
    diff = offset(axis, h) - offset(axis, -h)
    rot = norm(diff) * fps / (2 * h)
    wiggle = norm(front - rear)
    bend = norm(facing - unit(center - tail))
    jitter = norm(head - smooth(head, max(1, round(0.10 * fps))))
    stride = norm(u)
    return dict(
        nose=head,
        mid=center,
        tail=tail,
        axis=axis,
        facing=facing,
        scale=scale,
        span=length,
        frontlen=norm(head - center),
        speed=stride,
        v=u,
        head_speed=norm(front),
        tail_speed=norm(rear),
        rot=rot,
        bend=bend,
        flex=wiggle,
        jitter=jitter,
        forward=dot(axis, u),
    )


def signature(a, fps):
    """Window descriptors. Directional motion, extension, turning and distal activity."""
    h = max(1, round(0.14 * fps))

    def avg(x):
        return smooth(x, h)

    speed = avg(a["speed"])
    return np.column_stack(
        [
            np.log1p(4 * speed),
            np.log1p(3 * avg(a["tail_speed"])),
            np.log1p(3 * avg(a["head_speed"])),
            np.log1p(avg(a["rot"])),
            np.log1p(avg(a["flex"])),
            3 * avg(a["span"] - 1),
            1.3 * avg(a["bend"]),
            np.log1p(20 * avg(a["jitter"])),
            np.arcsinh(2 * avg(a["forward"])),
            np.log1p(2 * smooth(a["speed"], round(0.45 * fps))),
        ]
    )


def distances(x, centers):
    return (x * x).sum(1)[:, None] + (centers * centers).sum(1) - 2 * (x @ centers.T)


def discover(x, k=12):
    """Deterministic k-means on unlabeled poses. No labels supplied here."""
    rng = np.random.default_rng(41)
    means = np.median(x, axis=0, keepdims=True)
    for _ in range(k - 1):
        d = np.maximum(0, distances(x, means).min(1))
        means = np.vstack([means, x[rng.choice(len(x), p=d / d.sum())]])
    for _ in range(60):
        label = distances(x, means).argmin(1)
        new = np.stack([x[label == j].mean(0) for j in range(k)])
        if np.max(abs(means - new)) < 0.001:
            break
        means = new
    return means


def pair_motion(a, b, fps):
    """Body lengths are measured in units of the focal animal."""
    factor = b["scale"] / a["scale"]
    mid = b["mid"] * factor
    to = mid - a["mid"]
    n, other = a["nose"], b["nose"] * factor
    dist = norm(to)
    rel = to / np.maximum(dist, 1e-5)[:, None]
    return dict(
        distance=dist,
        nose_gap=norm(n - other),
        face=norm(n - (0.72 * other + 0.28 * mid)),
        toward=dot(a["v"], rel),
        facing=dot(a["axis"], rel),
        behind=dot(b["axis"], rel),
        target_head_speed=factor * b["head_speed"],
        flank=norm(n - (0.55 * mid + 0.45 * b["tail"] * factor)),
        near=norm(n - mid),
    )


def clip(x):
    return np.clip(x, 0, 1)


def _open_margins(a, fps):
    """Open-field proxies calibrated on Mlost batch 2 trials 1–2 only."""
    speed, head = a["speed"], a["head_speed"]
    r = round(0.28 * fps)
    # Limited displacement and yaw. A motionless nose is insufficient.
    looking = (
        clip(1 - speed / 0.45)
        + clip(1 - a["rot"])
        + clip((a["span"] - 0.65) / 0.15)
        + 1.5 * clip((head - 0.04) / 0.16)
        - clip(head)
    )
    scan = np.minimum((smooth(looking, r) - 2.9) / 4.5, smooth(head, r) - 0.08)
    # Standing sniffs have more head than tail motion. Walking sniffs keep
    # the body extended but exclude rapid turns and fast straight runs.
    straight = clip((a["span"] - 0.7) / 0.2) * clip(2.5 - a["rot"])
    stand = straight * clip(1 - speed) * clip((head - a["tail_speed"]) / 0.5)
    walk = straight * clip(a["forward"]) * clip(2.5 - speed)
    sniff = np.maximum(smooth(stand, r) - 0.3, smooth(walk, r) - 0.25)
    return scan, sniff


def terms(action, a, p, fps):
    """Bound individual cues before temporal integration."""
    if action == "groom":
        speed, head, tail = a["speed"], a["head_speed"], a["tail_speed"]
        # The nose may oscillate even when its net speed is small.
        flick = 30 * a["jitter"]
        active = clip((head + flick) / 0.08)
        tuck = clip((0.55 - a["frontlen"]) / 0.2) * active
        short = clip((0.95 - a["span"]) / 0.35) * active
        still = clip(1 - speed / 0.6) * clip(1 - a["rot"] / 2)
        return np.column_stack(
            [
                tuck,
                still * clip((flick - 1.5 * tail) / (0.4 + speed)),
                short * clip(1 - speed / 0.32),
                tuck * clip(a["bend"]),
                clip(a["jitter"] / 0.025) * clip(1 - head / 0.65) * clip((1.05 - a["span"]) / 0.2),
            ]
        )
    if action == "sniff_face":
        # Reward nose proximity most, then mutual orientation, extension
        # of the focal mouse and a relatively still target head.
        return np.column_stack(
            [
                clip(1 - p["nose_gap"] / 0.4),
                clip(p["facing"] - p["behind"] - 0.3),
                clip((a["span"] - 0.7) / 0.3),
                clip(1 - p["target_head_speed"] / 1.5),
            ]
        )
    if action == "approach":
        # Approach requires forward travel by the focal animal. Credit the recent
        # advance until it reaches the partner, but give less credit during contact.
        h, k = round(fps / 4), round(fps)
        flank, dist = p["flank"], p["distance"]
        before = np.maximum(offset(flank, -h), offset(flank, -k))
        after = np.minimum(offset(flank, h), offset(flank, k))
        start = 0.5 * (offset(dist, -h) + offset(dist, -k))
        travel = offset(clip(p["toward"] / 1.4), -h)
        facing = clip((p["facing"] - 0.4) / 0.6)
        gain = before - after
        # A parallel run or a stop well short of the partner earns no extra credit.
        reach = clip(np.minimum(gain, 1.25 - after) / 0.75)
        return np.column_stack(
            [
                travel * offset(facing, -h) * (0.5 + 0.5 * reach),
                clip(gain / 1.25) * clip((1 - after) / 0.6),
                clip((start - 0.9) / 0.9),
                travel * facing * clip((flank - 0.1) / 0.5),
            ]
        )
    raise ValueError(action)


# Weights, smoothing radius in 30 Hz frames and threshold, selected on
# separate CalMS21 Task 3 training clips for each action.
RULES = {
    "groom": ([2, 2, 2, 1, 2], 30, 3.05),
    "sniff_face": ([1, 0.25, 0.25, 0.25], 20, 0.875),
    "approach": ([2, 2, 1, 1], 8, 3.3),
}


def _radius(action, fps):
    return round(RULES[action][1] * fps / 30)


def rule_score(action, a, p, fps):
    weights, _, cut = RULES[action]
    # Linearity lets us filter one combined signal instead of all cues.
    score = terms(action, a, p, fps) @ weights
    return smooth(score, _radius(action, fps)) - cut


def interpolate(x):
    """Fill for numerical filtering only. Eligibility is decided separately."""
    if np.isfinite(x).all():
        return x
    ar = x.reshape(len(x), -1).copy()
    idx = np.arange(len(x))
    for col in ar.T:
        good = np.isfinite(col)
        if good.all():
            continue
        col[~good] = np.interp(idx[~good], idx[good], col[good]) if good.any() else 0
    return ar.reshape(x.shape)


# 31 unlabeled open-field recordings, trial 4 through 34. Rows are motor motifs.
# fmt: off
CENTERS = np.array([
    [1.53165430, 1.30834437, 1.41276137, 0.41150873, 0.45861928, 0.01909464, 0.23658153, 0.31153276, 1.32005700, 1.02212068],
    [2.34530756, 2.06812196, 2.08302061, 0.35490853, 0.38718846, 0.06990273, 0.17441717, 0.28784129, 2.24916288, 1.63575551],
    [0.16616904, 0.09558358, 0.27852322, 0.12273077, 0.11349181, -0.83228445, 0.77189687, 0.14318176, -0.00087174, 0.11695475],
    [1.65435024, 1.34236534, 1.74041356, 1.01252579, 0.98220417, -0.23992117, 0.60316728, 0.35902453, 1.40054081, 1.13143970],
    [1.05152982, 0.88278976, 1.14370918, 0.46341682, 0.50329110, -0.05141789, 0.32185367, 0.29293304, 0.72146850, 0.74610444],
    [0.70773525, 0.60462094, 1.35141900, 0.80701376, 0.75121155, -0.43220254, 0.61472342, 0.33906661, -0.05285960, 0.51764301],
    [0.58043283, 0.44610757, 0.82745839, 0.30378333, 0.36339775, 0.03277503, 0.28194283, 0.24461768, 0.10557789, 0.48199130],
    [1.16973199, 0.95132662, 1.63259775, 0.81205664, 0.82517062, -0.16062457, 0.46658881, 0.41440012, -0.75067211, 0.73979896],
    [1.12210919, 0.96758993, 1.61170075, 1.07598478, 0.99920086, -0.44876386, 0.79368380, 0.35931191, 0.58532945, 0.78404442],
    [1.99851003, 1.72427035, 1.79662820, 0.52304513, 0.55074446, 0.00910710, 0.25132364, 0.32132637, 1.86072193, 1.35333422],
    [0.44968178, 0.32224904, 0.86311423, 0.43915640, 0.41215526, -0.57848771, 0.58505815, 0.25706130, -0.02936083, 0.31096978],
    [0.14379648, 0.08827296, 0.22988671, 0.07808569, 0.09360937, -0.25846894, 0.31562316, 0.08987658, 0.00016067, 0.13329315],
])
# fmt: on

ACTIONS = ("explore", "groom", "sniff_face", "chase", "approach", "sniff", "follow")


def _classify(a, valid, fps):
    # The squared norm of each query cancels across all prototypes.
    affinity = signature(a, fps) @ CENTERS.T
    affinity -= 0.5 * dot(CENTERS, CENTERS)
    z = affinity.argmax(1).astype(np.int8)
    z[~valid] = -1
    return z


def match_motifs(line, valid, fps, scale=None):
    """Keep missing decisions distinct from negative activity."""
    if not valid.any():
        return np.full(len(line), -1, dtype=np.int8)
    clean = line.copy()
    clean[~valid] = np.nan
    return _classify(motion(interpolate(clean), fps, scale), valid, fps)


def _support(seen, fps, *paths):
    """Allow sparse, bounded omissions as filter context, never at the decision."""
    spans = np.flatnonzero(np.diff(~seen, prepend=False, append=False)).reshape(-1, 2)
    start, stop = spans.T
    limit = max(1, round(0.3 * fps))
    short = (start > 0) & (stop < len(seen)) & (stop - start <= limit)
    if short.any():
        i = np.flatnonzero(short)
        left, right = start[i] - 1, stop[i]
        for path in paths:
            axis, mid = path["axis"], path["mid"]
            short[i] &= dot(axis[left], axis[right]) > 0
            short[i] &= norm(mid[left] - mid[right]) <= 0.15 + 3 * (right - left) / fps

    hard = spans[~short]
    loss = (~seen).astype(int)
    # An observed center reaching into a hard gap must touch its first or last frame.
    if len(hard):
        loss[hard[:, 0]] = loss[hard[:, 1] - 1] = len(seen)
    sums = np.r_[0, loss.cumsum()]

    def window(radius):
        n = 2 * radius + 1
        missing = np.full(len(seen), n, dtype=int)
        if len(seen) >= n:
            missing[radius : len(seen) - radius] = sums[n:] - sums[:-n]
        return seen & (missing <= max(1, n // 5)), missing / n

    return window, hard


def _pursuit(a, b, fps, seen, use, hard):
    """Isolate the long pursuit context. A missing pose still ends the bout."""
    from pursuit import detect

    if not len(hard):
        return detect(a, b, fps, seen)
    h = max(1, round(0.15 * fps))

    def section(path, sl):
        part = {k: v[sl] for k, v in path.items() if k != "scale"}
        # This is the only derivative read by pursuit from the original paths.
        axis = part["axis"]
        part["rot"] = norm(offset(axis, h) - offset(axis, -h)) * (fps / (2 * h))
        return dict(part, scale=path["scale"])

    out = np.zeros(len(seen), np.int8)
    for lo, hi in np.r_[0, hard.ravel(), len(seen)].reshape(-1, 2):
        sl = slice(lo, hi)
        if use[sl].any():
            out[sl] = detect(section(a, sl), section(b, sl), fps, seen[sl])
    return out


def _radial_face(a, p, radius):
    """For a dark and a pale animal on bedding, require sustained nose contact."""
    near = 1 - 2 * p["nose_gap"]
    facing = 0.25 + 2 * (p["facing"] - p["behind"])
    moving = 5 * (a["head_speed"] - 0.05)
    steady = 1.5 - a["rot"] / 3
    # The weakest cue limits evidence. A transient pass or parallel pair is insufficient.
    contact = clip(np.minimum(np.minimum(near, facing), np.minimum(moving, steady)))
    return offset(smooth(contact, radius), -radius) - 0.4


def _early_approach(a, b, seen, fps, supported, radius):
    h, k = max(1, round(0.25 * fps)), max(2, round(0.5 * fps))
    missing = np.r_[0, (~seen).cumsum()]
    # Keep the normal edge policy. Only replace absent interior context
    # when the preceding half-second is fully observed for both mice.
    use = ~supported
    use[:max(k, radius)] = use[-radius:] = False
    use[k:] &= missing[k + 1:] == missing[:-k - 1]
    i = np.flatnonzero(use)
    active = np.zeros_like(use)
    if i.size:
        # Ignore partner heading. Normalize by the observed focal span, and
        # hold the partner fixed to measure the focal animal's own advance.
        x, y = a["mid"], b["mid"] * (b["scale"] / a["scale"])
        size = 0.5 * (a["span"][i] + a["span"][i - k])
        rel = y[i] - x[i]
        now = norm(rel)
        along = dot(a["axis"][i], rel)
        start = norm(y[i - k] - x[i - k])
        own = norm(y[i] - x[i - h]) - now
        active[i] = (
            (along > 0.8 * now)
            & (now * now - along * along < (0.55 * size) ** 2)
            & (own > 0.12 * size)
            & (start - now > 0.2 * size)
            & (start > 1.1 * size)
            & (now < 2.2 * size)
        )
    return use, active


def local_ethogram(poses, fps, *, radial=False):
    """A decision requires observed participants and enough reliable context."""

    line, quality = poses["line"], poses["quality"]
    T, N = quality.shape
    seen = (quality == 2) & np.isfinite(line).all(axis=(2, 3))
    motions = []
    clusters = np.full((T, N), -1, dtype=np.int8)
    states = np.full((T, N, len(ACTIONS)), -1, dtype=np.int8)
    bouts = []
    hold = max(2, round(0.2 * fps))
    velocity_radius = max(1, round(0.15 * fps))
    groom_radius = velocity_radius + _radius("groom", fps)
    contact_radius = max(1, round(fps / 6))
    face_radius = velocity_radius + (2 * contact_radius if radial else _radius("sniff_face", fps))
    approach_radius = max(velocity_radius, round(fps)) + _radius("approach", fps)

    def accept(action, i, j, mask, positive):
        # Merge targets as we go. A positive for any one partner overrides
        # negatives, and unavailable windows remain -1 if no partner was seen.
        active = positive & mask
        intervals = np.flatnonzero(np.diff(active, prepend=False, append=False)).reshape(-1, 2)
        for a, b in intervals:
            if b - a < hold:
                active[a:b] = False
            else:
                bouts.append(dict(kind=action, mouse=i, other=j, start=int(a), stop=int(b)))
        col = states[:, i, ACTIONS.index(action)]
        np.maximum(col, active, where=mask, out=col)

    def named(action, i, j, support, a, p=None, extra=None):
        use, loss = support
        if use.any():
            if radial and action == "sniff_face":
                margin = _radial_face(a, p, contact_radius)
                span = 1
            else:
                margin = rule_score(action, a, p, fps)
                span = sum(RULES[action][0])
            # Missing evidence widens the abstention band around the cutoff.
            uncertain = (loss > 0) & (np.abs(margin) <= 0.1 * span * loss)
            use = use & ~uncertain
            positive = margin > 0
            if extra is not None:
                from pursuit import sustain

                # Keep the original duration decision. Join adjacent accepted bouts.
                positive = sustain(use & positive, hold) | sustain(extra[1], hold)
                use |= extra[0]
            accept(action, i, j, use, positive)
        elif extra is not None:
            accept(action, i, j, *extra)

    for i in range(N):
        good = seen[:, i]
        if not good.any():
            motions.append(None)
            continue
        raw = line[:, i].copy()
        raw[~good] = np.nan
        length = max(1.0, float(np.percentile(norm(raw[good, 0] - raw[good, 2]), 70)))
        u = motion(interpolate(raw), fps, length)
        motions.append(u)
        window, hard = _support(good, fps, u)
        # Motifs keep the original edge padding, but not across a long gap.
        available = good.copy()
        radius = velocity_radius + round(0.45 * fps)
        for lo, hi in hard:
            available[max(0, lo - radius) : hi + radius] = False
        clusters[:, i] = _classify(u, available, fps)
        use, loss = window(velocity_radius + round(0.28 * fps))
        if use.any():
            scan, sniff = _open_margins(u, fps)
            use &= (loss == 0) | (np.abs(scan) > 0.1 * loss)
            accept("explore", i, -1, use, scan > 0)
            use &= (loss == 0) | (np.abs(sniff) > 0.1 * loss)
            accept("sniff", i, -1, use, (sniff > 0) & (scan <= 0))
        named("groom", i, -1, window(groom_radius), u)
    for i, a in enumerate(motions):
        if a is None:
            continue
        for j, b in enumerate(motions):
            if i == j or b is None:
                continue
            together = seen[:, i] & seen[:, j]
            window, hard = _support(together, fps, a, b)
            face = window(face_radius)
            approach = window(approach_radius)
            pair = None
            if face[0].any() or approach[0].any():
                pair = pair_motion(a, b, fps)
                named("sniff_face", i, j, face, a, pair)
            extra = None
            if radial and not together.all():
                extra = _early_approach(a, b, together, fps, approach[0], approach_radius)
            named("approach", i, j, approach, a, pair, extra)
            use, _ = window(round(0.85 * fps))
            if use.any():
                predicted = _pursuit(a, b, fps, together, use, hard)
                accept("follow", i, j, use, predicted == 2)
                accept("chase", i, j, use, predicted == 1)
    return dict(
        cluster=clusters,
        states=states,
        actions=ACTIONS,
        bouts=sorted(bouts, key=lambda e: e["start"]),
    )
