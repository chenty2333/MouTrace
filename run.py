"""MouTrace — produce tracks, kinematic events, lab summaries and a portable replay."""
import base64
import csv
import ctypes
import gc
import json
import os
import queue
import sys
import threading
from math import isfinite
from pathlib import Path

import cv2 as cv
import numpy as np

from arena import _texture_model, denoise_if_noisy, detect_coat_from_gray, frame_to_gray, inspect_scene, open_capture
from behavior import STATES, analyze, mouse_ids
from ethology import local_ethogram
from patterns import MOTIFS, observe, posture, resolve
from stabilize import IncrementalStabilizer, probe_camera_motion
from tracker import linear_sum_assignment, relink_chunks, track


def _radial_calibration(meta):
    """Inline gate for radial_pose so normal videos never import radial_pose."""
    if meta['count'] == 2 and meta['mode'] == 'mixed':
        model = meta.get('_params', {}).get('texture')
        if model and model['span'] > 45 and meta['length'] >= 24:
            return meta['length'], model['center'], model['span']
    return None


class _ChunkReader:
    """Single-worker background chunk reader without concurrent.futures overhead."""

    def __init__(self, fn):
        self._fn = fn
        self._req = queue.Queue(maxsize=1)
        self._res = queue.Queue(maxsize=1)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            item = self._req.get()
            if item is None:
                return
            try:
                self._res.put((True, self._fn(*item)))
            except BaseException as exc:
                self._res.put((False, exc))

    def submit(self, *args):
        self._req.put(args)

    def result(self):
        ok, val = self._res.get()
        if not ok:
            raise val
        return val

    def shutdown(self):
        self._req.put(None)
        self._thread.join(timeout=5.0)


def _trim_heap():
    """Return freed heap arenas to the OS immediately (Linux glibc)."""
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError:
        pass


def _resolve_coat_override(coat=None, light=None):
    if coat in ('dark', 'light', 'mixed'):
        return coat
    if light is True:
        return 'light'
    if light is False:
        return 'dark'
    return None


def _video_info(video):
    cap = open_capture(video, width_hint=1920)
    try:
        fps = float(cap.get(cv.CAP_PROP_FPS))
        w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        return total, fps, w, h
    finally:
        cap.release()


def _check_short_video(total, fps, width, height):
    if not np.isfinite(fps) or fps <= 0 or min(width, height) <= 0:
        raise ValueError('decode')
    if fps > 120 or (0 < total < 10_000_000 and total / fps > 10.5):
        raise ValueError('duration')
    if width * height > 4096 * 2160:
        raise ValueError('area')


def _work_ratio(w, h, est_length=None, *, max_side=224, cap_side=640):
    """Choose lean working scale keeping mouse bodies >=25 px (and uncropped ROIs sharp)."""
    r_base = max_side / max(1, max(w, h))
    if est_length and est_length > 1.0:
        r = max(r_base, min(1.0, 25.0 / float(est_length)))
    else:
        # Unknown animal scale inside a manual/uncropped ROI: preserve >=540px so tiny mice stay crisp.
        r = max(r_base, 540.0 / max(1, max(w, h)))
    return float(min(1.0, min(r, cap_side / max(1, max(w, h)))))


def _gray_crop(img, roi, dst, light):
    # Gray conversion precedes the resize. Reversing these operations changes
    # rounding, which can affect segmentation at the threshold.
    x, y, w, h = roi
    crop = img[y:y + h, x:x + w]
    if dst.shape != (h, w):
        gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY) if img.ndim == 3 else crop
        cv.resize(gray, dst.shape[::-1], dst=dst, interpolation=cv.INTER_LINEAR)
    elif img.ndim == 3:
        cv.cvtColor(crop, cv.COLOR_BGR2GRAY, dst=dst)
    else:
        dst[:] = crop
    if light:
        cv.bitwise_not(dst, dst=dst)


def _working_side(scene):
    """Keep the inspection scale when downsampling erases a coat's texture contrast."""
    if '_bedding' in scene:
        return max(scene['_bedding'][0][0].shape)
    sample = scene.get('_scene_gray')
    if scene['coat'] == 'mixed' and scene['count'] == 2 and sample is not None:
        w, h = scene['roi'][2:]
        ratio = _work_ratio(w, h, est_length=scene['length'])
        side = max(sample.shape[1:])
        if side > round(max(w, h) * ratio):
            small = _resize_samples(sample, (max(2, round(w * ratio)), max(2, round(h * ratio))))
            # Sampling can retain the studio-range luma plane, whereas
            # video tracking uses the luminance after RGB conversion.
            if small.min() >= 16 and small.max() <= 235:
                lut = np.clip((np.arange(256) - 16) * (255 / 219), 0, 255).astype(np.uint8)
                small = lut[small]
            model = _texture_model(small)
            if model is None or not model["span"]:
                return side
    return 224


def read(
    video,
    roi,
    light=False,
    short=False,
    *,
    stabilize=False,
    return_valid=False,
    need_photos=True,
    est_length=None,
    max_photos=200,
    need_chroma=True,
    work_side=224,
):
    x, y, w, h = roi
    # Use identical BGR->gray conversion for HTML and --no-html so CSV tables match byte-for-byte.
    cap = open_capture(video, width_hint=1920)
    try:
        fps = float(cap.get(cv.CAP_PROP_FPS))
        W = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > W or y + h > H or not np.isfinite(fps) or fps <= 0:
            raise ValueError('crop')
        if short:
            _check_short_video(total, fps, W, H)
        elif W < 1000 and (os.cpu_count() or 1) > 2 and not os.environ.get('MOUTRACE_DECODE_THREADS'):
            cap.release()
            cap = open_capture(video, width_hint=W)

        left, top = max(0, x - 32), max(0, y - 25)
        right, bottom = min(W, x + w + 40), min(H, y + h + 59)
        view = (right - left, bottom - top)
        known = int(total) if 0 < total < 10_000_000 else 0
        ratio = _work_ratio(w, h, est_length=est_length, max_side=work_side, cap_side=640)
        view_ratio = min(1.0, (380 if short else 440) / max(1, max(view)))
        if short:
            expected = max(2, min(1200, known or round(10 * fps)))
            ratio = min(ratio, float(np.sqrt(14_000_000 / max(1, expected * w * h))))
            view_ratio = min(view_ratio, float(np.sqrt(28_000_000 / max(1, expected * w * h))))
        dims = (max(2, round(w * ratio)), max(2, round(h * ratio)))
        if min(dims) < 2:
            raise ValueError('area')

        alloc = expected if short else (known if 2 <= known <= 650 else 160)
        buf = np.empty((alloc, dims[1], dims[0]), dtype=np.uint8)
        n_read = 0
        photos = []
        encoded = 0
        chroma_buf = None
        ch_dims = (max(8, dims[0] // 4), max(8, dims[1] // 4))
        color_checked = False
        stab = IncrementalStabilizer(W, H, work_max_side=320) if stabilize else None
        quality = 82 if short else 90
        img = None
        while True:
            ok, img = cap.read(img if stab is None else None)
            if not ok:
                break
            if short:
                if n_read + 1 > 10.001 * fps:
                    raise ValueError('duration')
                if (n_read + 1) * dims[0] * dims[1] > 44_000_000:
                    raise ValueError('area')
            frame = img
            if stab is not None:
                if frame.ndim == 2:
                    frame = frame_to_gray(frame, H, W)
                frame = stab.step(frame)
            if n_read >= len(buf):
                new_n = max(len(buf) * 2, n_read + 64)
                if short:
                    new_n = min(new_n, int(10.001 * fps), 44_000_000 // (dims[0] * dims[1]))
                new_buf = np.empty((new_n, dims[1], dims[0]), dtype=np.uint8)
                new_buf[:n_read] = buf[:n_read]
                buf = new_buf
                if chroma_buf is not None:
                    new_ch = np.empty((new_n, ch_dims[1], ch_dims[0], 2), dtype=np.uint8)
                    new_ch[:n_read] = chroma_buf[:n_read]
                    chroma_buf = new_ch
            if frame.ndim != 2 and need_chroma:
                roi_bgr = frame[y : y + h, x : x + w]
                if not color_checked:
                    color_checked = True
                    # Allocate tiny 1/4-res Lab (a*, b*) buffer (~0.6 MB) ONLY for multi-mouse color videos.
                    if float(np.abs(roi_bgr[::4, ::4, 0].astype(np.int16) - roi_bgr[::4, ::4, 2].astype(np.int16)).mean()) > 4.0:
                        chroma_buf = np.empty((len(buf), ch_dims[1], ch_dims[0], 2), dtype=np.uint8)
                if chroma_buf is not None:
                    small_bgr = cv.resize(roi_bgr, ch_dims, interpolation=cv.INTER_LINEAR)
                    chroma_buf[n_read] = cv.cvtColor(small_bgr, cv.COLOR_BGR2LAB)[:, :, 1:]
            _gray_crop(frame, roi, buf[n_read], light)
            if need_photos:
                preview = frame[top:bottom, left:right]
                if view_ratio < 1.0:
                    preview = cv.resize(preview, None, fx=view_ratio, fy=view_ratio, interpolation=cv.INTER_LINEAR)
                _, jpg = cv.imencode('.jpg', preview, [cv.IMWRITE_JPEG_QUALITY, quality])
                encoded += len(jpg)
                if short and encoded > 24_000_000:
                    raise ValueError('area')
                photos.append(base64.b64encode(jpg).decode('ascii'))
            n_read += 1
        img = frame = None
    finally:
        cap.release()
    if n_read < 2:
        raise ValueError('decode')
    valid_fov = stab.valid_roi_mask(roi, dims) if stab is not None else None
    del stab
    out_gray = buf[:n_read].copy() if n_read < len(buf) * 0.85 else buf[:n_read]
    out_chroma = (chroma_buf[:n_read].copy() if n_read < len(buf) * 0.85 else chroma_buf[:n_read]) if chroma_buf is not None else None
    del buf, chroma_buf
    _trim_heap()
    if return_valid:
        return out_gray, fps, photos, [left, top], view, valid_fov, out_chroma
    return out_gray, fps, photos, [left, top], view


def _frame_batches(frames, fps, ids):
    """Build frame-major CSV columns in bounded batches, one timestamp per frame."""
    n = len(ids)
    step = max(1, 4096 // n)
    for start in range(0, frames, step):
        stop = min(start + step, frames)
        times = [round(t / fps, 5) for t in range(start, stop)]
        yield slice(start, stop), (
            np.arange(start, stop).repeat(n).tolist(),
            np.repeat(times, n).tolist(),
            ids * (stop - start),
        )


def _csv_numbers(values, valid=True, decimals=3):
    # Preserve NumPy's float32 formatting. Converting to Python floats first
    # would expose binary roundoff in the CSV even after rounding.
    values = values.ravel().round(decimals)
    keep = np.isfinite(values) & valid
    if keep.all():
        return values
    return [v if ok else None for v, ok in zip(values, keep)]


def _json_numbers(values, decimals):
    rounded = values.round(decimals)
    missing = ~np.isfinite(rounded)
    if missing.any():
        rounded = rounded.astype(object)
        rounded[missing] = None
    return rounded.tolist()


def export_pose(out, z, fps, ids, *, idx=None, build_json=True):
    with (out / 'pose.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                'frame,time_s,id,quality,nose_x,nose_y,mid_x,mid_y,tailbase_x,tailbase_y,'
                'axis_deg,heading_deg,bend_deg,span_px,window_shift_bl,window_turn_deg,'
                'window_stretch_bl,window_bend_deg,pattern'
            ).split(',')
        )
        labels = ('hidden', 'axis', 'directed')
        for sl, prefix in _frame_batches(len(z['quality']), fps, ids):
            quality = z['quality'][sl].ravel()
            directed = quality == 2
            lines = z['line'][sl].reshape(-1, 6)
            windows = z['window'][sl].reshape(-1, 4)
            motifs = z['motif'][sl].ravel()
            writer.writerows(zip(
                *prefix, map(labels.__getitem__, quality),
                *(_csv_numbers(col, directed) for col in lines.T),
                *(_csv_numbers(z[key][sl]) for key in ('axis', 'heading', 'bend', 'span')),
                *(_csv_numbers(col) for col in windows.T),
                (MOTIFS[m] if m >= 0 else '' for m in motifs),
                strict=True,
            ))
    with (out / 'patterns.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(
            ('kind,id,start_frame,stop_exclusive,start_s,end_s,pattern,net_turn_deg,shift_bl').split(',')
        )
        for e in sorted(z['rotations'] + z['bouts'], key=lambda d: d['start']):
            a, b = e['start'], e['stop']
            motif = 'motif' in e
            writer.writerow(
                [
                    'pattern' if motif else 'turning_interval',
                    ids[e['mouse']],
                    a,
                    b,
                    round(a / fps, 5),
                    round(b / fps, 5),
                    MOTIFS[e['motif']] if motif else '',
                    e.get('turn', ''),
                    e.get('shift', ''),
                ]
            )
    if not build_json:
        return {}
    # Nulls travel through JSON, never substitute the center for invisible endpoints.
    raw = {}
    for key, value in z.items():
        if isinstance(value, list):
            raw[key] = value
        else:
            arr = value[idx] if idx is not None else value
            if arr.dtype.kind == 'f':
                raw[key] = _json_numbers(arr, 3)
            else:
                raw[key] = arr.tolist()
    return raw


def export_behavior(out, eth, fps, ids, *, idx=None, build_json=True):
    with (out / 'ethogram.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'time_s', 'id', 'cluster', *eth['actions']])
        for sl, prefix in _frame_batches(len(eth['cluster']), fps, ids):
            clusters = eth['cluster'][sl].ravel()
            states = eth['states'][sl].reshape(len(clusters), -1)
            cols = [np.where(col >= 0, col, None).tolist() for col in (clusters, *states.T)]
            writer.writerows(zip(*prefix, *cols, strict=True))
    with (out / 'candidates.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['candidate', 'agent', 'target', 'start_frame', 'stop_exclusive', 'start_s', 'end_s', 'duration_s'])
        for e in eth['bouts']:
            a, b, j = e['start'], e['stop'], e['other']
            writer.writerow(
                [e['kind'], ids[e['mouse']], ids[j] if j >= 0 else '', a, b, round(a / fps, 5), round(b / fps, 5), round((b - a) / fps, 5)]
            )
    if not build_json:
        return {}
    out_d = {}
    for k_name, v in eth.items():
        if isinstance(v, np.ndarray):
            out_d[k_name] = (v[idx] if idx is not None else v).tolist()
        else:
            out_d[k_name] = v
    return out_d


def export_summary(out, summary):
    cols = [
        'id',
        'distance_px',
        'mean_speed_px_s',
        'max_speed_px_s',
        'distance_cm',
        'mean_speed_cm_s',
        'max_speed_cm_s',
        'immobile_s',
        'moving_s',
        'fast_s',
        'center_time_s',
        'center_pct',
        'border_time_s',
        'center_entries',
        'near_time_s',
        'visible_pct',
        'review_frames',
    ]
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for row in summary:
            writer.writerow(['' if row[c] is None else row[c] for c in cols])


def _body_boxes(bodies, sizes):
    """Half-open silhouette bounds and support area in working pixels."""
    bounds = np.full((*sizes.shape, 5), np.nan, dtype=np.float32)
    for t, row in enumerate(bodies):
        for i, points in enumerate(row):
            if len(points) and sizes[t, i]:
                x, y, w, h = cv.boundingRect(np.asarray(points, dtype=np.int32))
                bounds[t, i] = x, y, x + w, y + h, len(points)
    return bounds


def _native_boxes(bounds, sizes, gap, scale, roi, length):
    """Body boxes, excluding unsegmented tails. Score orders detections only."""
    lo, hi, area = bounds[..., :2], bounds[..., 2:4], bounds[..., 4]
    # Compensate for lost outline at coarse working resolution. The tracker
    # normally operates near 36 pixels per body, with two pixels per side here.
    pad = np.clip(72 / (hi - lo).max(axis=-1), 1, 5)
    ratio = 2 * area / (length / scale.mean())**2
    gap_cost = np.where(np.isfinite(gap), gap / length, 0.0)
    score = np.minimum(ratio, 1 / ratio) / (pad * np.sqrt(np.maximum(sizes, 1)) * (1 + gap_cost))
    # These are pixel edges, not centers. An edge at zero stays on the ROI edge.
    origin = np.asarray(roi[:2])
    out = np.empty_like(bounds)
    out[..., :2] = origin + np.maximum(lo - pad[..., None], 0) * scale
    out[..., 2:4] = origin + np.minimum((hi + pad[..., None]) * scale, roi[2:])
    out[..., 4] = score
    return out


def export(out, pos, k, gap, check, b, poses, fps, photos, origin, length, *, boxes, scale, roi, arena_cm=None, replay_stride=1, build_json=True, radial=False):
    out.mkdir(exist_ok=True, parents=True)
    frames, n = pos.shape[:2]
    ids = mouse_ids(n)
    v, s, path, neighbors = (b[f] for f in ('speed', 'state', 'path', 'neighbors'))
    check = check | (b['group'] == 0)
    in_center = b.get('in_center')
    cm_per_px = b.get('cm_per_px')

    with (out / 'tracks.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(
            'frame,time_s,id,x_px,y_px,smooth_x_px,smooth_y_px,speed_px_s,path_px,state,neighbors,group_size,silhouette_size,fb_gap_px,review,in_center,speed_cm_s,path_cm,bbox_x1,bbox_y1,bbox_x2,bbox_y2,box_score'.split(
                ','
            )
        )
        for sl, prefix in _frame_batches(frames, fps, ids):
            detected = _native_boxes(boxes[sl], k[sl], gap[sl], scale, roi, length)
            detected[b['group'][sl] == 0] = np.nan
            blank = [None] * len(prefix[0])
            center = blank
            if in_center is not None:
                center = np.where(b['group'][sl] > 0, in_center[sl].astype(int), None).ravel()
            v_cm = p_cm = blank
            if cm_per_px:
                v_cm = [round(speed * cm_per_px, 3) if isfinite(speed) else None for speed in v[sl].ravel().tolist()]
                p_cm = [round(dist * cm_per_px, 3) for dist in path[sl].ravel().tolist()]
            writer.writerows(zip(
                *prefix,
                *(_csv_numbers(col) for col in pos[sl].reshape(-1, 2).T),
                *(_csv_numbers(col) for col in b['smooth'][sl].reshape(-1, 2).T),
                _csv_numbers(v[sl]), _csv_numbers(path[sl]),
                map(STATES.__getitem__, s[sl].ravel()),
                neighbors[sl].ravel(),
                b['group'][sl].ravel(), k[sl].ravel(), _csv_numbers(gap[sl]),
                check[sl].ravel().astype(int), center, v_cm, p_cm,
                *(_csv_numbers(col) for col in detected[..., :4].reshape(-1, 4).T),
                _csv_numbers(detected[..., 4], decimals=6),
                strict=True,
            ))
    with (out / 'events.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(
            'kind,ids,start_frame,stop_exclusive,start_s,end_s,duration_s,review_frames,mean_speed_px_s,min_distance_px,approach_start_frame,closing_px,first_id_px,second_id_px,approach_review_frames'.split(
                ','
            )
        )
        for e in b['events']:
            a, z = e['start'], e['stop']
            near = e['kind'] == 'near'
            writer.writerow(
                [
                    e['kind'],
                    e['ids'],
                    a,
                    z,
                    round(a / fps, 5),
                    round(z / fps, 5),
                    round((z - a) / fps, 5),
                    e['review_frames'],
                    '' if near else e['value'],
                    e['value'] if near else '',
                    *[e.get(key, '') for key in ('approach_start', 'closing', 'first_px', 'second_px', 'approach_review')],
                ]
            )
    if b.get('summary') is not None:
        export_summary(out, b['summary'])

    idx = None
    if build_json and replay_stride > 1 and photos:
        m = len(photos)
        idx = np.minimum(frames - 1, np.arange(m) * replay_stride)

    pose_json = export_pose(out, poses, fps, ids, idx=idx, build_json=build_json)
    eth_json = export_behavior(out, local_ethogram(poses, fps, radial=radial), fps, ids, idx=idx, build_json=build_json)

    # Keep string ids for <=26 mice for backward compatibility, list for >26 mice.
    id_field = ''.join(ids) if n <= 26 else ids
    if not build_json:
        return dict(
            ids=id_field,
            fps=fps,
            length=round(float(length), 2),
            cm_per_px=cm_per_px,
            arena_cm=round(float(arena_cm), 2) if arena_cm else None,
            zone_rect=b.get('zone_rect'),
            summary=b.get('summary', []),
            photos=[],
            origin=origin,
        )

    sl = (lambda arr: arr[idx]) if idx is not None else (lambda arr: arr)
    data = dict(
        ids=id_field,
        fps=round(float(fps) / replay_stride, 4) if idx is not None else fps,
        length=round(float(length), 2),
        cm_per_px=cm_per_px,
        arena_cm=round(float(arena_cm), 2) if arena_cm else None,
        zone_rect=b.get('zone_rect'),
        summary=b.get('summary', []),
        pose=pose_json,
        eth=eth_json,
        photos=photos,
        origin=origin,
        xy=_json_numbers(sl(pos), 2),
        smooth=_json_numbers(sl(b['smooth']), 2),
        speed=_json_numbers(sl(v), 2),
        path=_json_numbers(sl(path), 4),
        states=sl(s).tolist(),
        sizes=sl(k).tolist(),
        review=sl(check).tolist(),
        groups=sl(b['group']).tolist(),
        events=b['events'],
    )
    if idx is not None:
        m = len(photos)
        # A line joining adjacent preview frames must not bridge hidden frames.
        data['gap_before'] = [
            (b['group'][start:stop + 1] == 0).any(axis=0).tolist()
            for start, stop in zip(np.r_[0, idx[:-1]], idx)
        ]

        def remap(items, extra_key=None):
            res = []
            for e in items:
                ns = min(m - 1, int(e['start']) // replay_stride)
                ne = min(m, max(ns + 1, (int(e['stop']) + replay_stride - 1) // replay_stride))
                row = {**e, 'start': ns, 'stop': ne, 'native_start': e['start'], 'native_stop': e['stop']}
                if extra_key and extra_key in row and row[extra_key] != '':
                    row['native_' + extra_key] = e[extra_key]
                    row[extra_key] = min(ns, int(row[extra_key]) // replay_stride)
                res.append(row)
            return res
        data['events'] = remap(data['events'], extra_key='approach_start')
        data['pose']['bouts'] = remap(data['pose']['bouts'])
        data['pose']['rotations'] = remap(data['pose']['rotations'])
        data['eth']['bouts'] = remap(data['eth']['bouts'])
    return data


def _subsample_replay(data, stride, total_frames):
    """Subsample embedded HTML replay arrays to match strided storyboard photos."""
    if stride <= 1 or not data['photos']:
        return data
    m = len(data['photos'])
    idx = [min(total_frames - 1, k * stride) for k in range(m)]

    def pick(seq):
        return [seq[i] for i in idx]

    def remap(items, extra_key=None):
        out = []
        for e in items:
            ns = min(m - 1, int(e['start']) // stride)
            ne = min(m, max(ns + 1, (int(e['stop']) + stride - 1) // stride))
            row = {**e, 'start': ns, 'stop': ne}
            if extra_key and extra_key in row and row[extra_key] != '':
                row[extra_key] = min(ns, int(row[extra_key]) // stride)
            out.append(row)
        return out

    sub = dict(data)
    sub['fps'] = round(float(data['fps']) / stride, 4)
    for key in ('xy', 'smooth', 'speed', 'path', 'states', 'sizes', 'review', 'groups'):
        sub[key] = pick(data[key])
    sub['events'] = remap(data['events'], extra_key='approach_start')
    sub_pose = dict(data['pose'])
    for key in ('line', 'quality', 'span', 'axis', 'heading', 'bend', 'window', 'motif'):
        sub_pose[key] = pick(data['pose'][key])
    sub_pose['bouts'] = remap(data['pose']['bouts'])
    sub_pose['rotations'] = remap(data['pose']['rotations'])
    sub['pose'] = sub_pose
    sub_eth = dict(data['eth'])
    for key in ('cluster', 'states'):
        sub_eth[key] = pick(data['eth'][key])
    sub_eth['bouts'] = remap(data['eth']['bouts'])
    sub['eth'] = sub_eth
    return sub


def movie(out, frames, fps):
    """Encode the same canvas at native timestamps. No external assets or server."""
    import shutil
    import subprocess
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which('google-chrome') or shutil.which('chromium'))
        page = browser.new_page()
        page.goto((out / 'MouTrace.html').resolve().as_uri())
        page.wait_for_function('window.ready === true')
        args = [
            'ffmpeg',
            '-loglevel',
            'error',
            '-y',
            '-f',
            'image2pipe',
            '-framerate',
            str(fps),
            '-c:v',
            'png',
            '-i',
            '-',
            '-an',
            '-c:v',
            'libx264',
            '-preset',
            'fast',
            '-crf',
            '16',
            '-pix_fmt',
            'yuv420p',
            '-movflags',
            '+faststart',
            str(out / 'MouTrace.mp4'),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as ff:
            for i in range(frames):
                data = page.evaluate('i => { draw(i); return canvas.toDataURL().split(",")[1] }', i)
                ff.stdin.write(base64.b64decode(data))
        browser.close()
        if ff.returncode:
            raise RuntimeError('ffmpeg failed')


def _resize_samples(frames, dims):
    samples = np.empty((len(frames), dims[1], dims[0]), dtype=frames.dtype)
    for i, frame in enumerate(frames):
        cv.resize(frame, dims, dst=samples[i], interpolation=cv.INTER_AREA)
    return samples


def _restore_coordinates(pos, gap, pose, scale, origin):
    if (scale != 1).any():
        pos[:] = (pos + 0.5) * scale - 0.5
        # Transform pixel centers in place. This is the largest array left
        # after streaming and contains six coordinates per animal per frame.
        line = pose['line'] = pose['line'].astype(np.float64, copy=False)
        line -= origin
        line += 0.5
        line *= scale
        line -= 0.5
        line += origin
        pose['span'] *= scale.mean()
        gap *= scale.mean()
    pos += origin


def process_stream(
    video,
    roi=None,
    count=None,
    threshold=None,
    length=None,
    out=Path('results'),
    *,
    coat=None,
    light=None,
    arena_cm=None,
    cm_per_px=None,
    center_frac=0.5,
    stabilize=True,
    chunk_size=84,
    overlap=6,
    max_photos=200,
    no_html=False,
):
    """Low-RAM chunked streaming tracker for long local videos (5-30+ minutes).

    Writes native-FPS CSV tables using one chunk buffer, or two when prefetching.
    Each buffer holds at most `chunk_size + overlap` frames.
    """
    coat_override = _resolve_coat_override(coat, light)
    scene = inspect_scene(video, roi=roi, coat=coat_override, return_mask=True)
    if roi is None:
        roi = tuple(scene['roi'])
    detected_coat = coat_override or scene['coat']
    dual = detected_coat == 'mixed'
    is_light = detected_coat == 'light'
    est_n = int(count) if count else int(scene['count'])
    est_length = float(length) if length else float(scene['length'])
    need_stab = bool(stabilize and scene.get('stabilized'))
    allow_tex = bool(scene.get('_has_texture') or not need_stab)
    auto_roi_flag = bool(scene.get('auto_roi'))
    raw_scene_mask = scene.get('arena_mask')
    scene_gray = scene.get('_scene_gray')
    bed = scene.get('_bedding') if threshold is None and est_n == scene['count'] else None
    work_side = _working_side(scene)
    del scene
    _trim_heap()

    total_est, fps, W, H = _video_info(video)
    x, y, w, h = roi
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > W or y + h > H or not np.isfinite(fps) or fps <= 0:
        raise ValueError('crop')

    left, top = max(0, x - 32), max(0, y - 25)
    right, bottom = min(W, x + w + 40), min(H, y + h + 59)
    view = (right - left, bottom - top)
    ratio = _work_ratio(w, h, est_length=est_length, max_side=work_side, cap_side=640)
    dims = (max(2, round(w * ratio)), max(2, round(h * ratio)))
    scale = np.array(roi[2:]) / np.array([dims[0], dims[1]], dtype=float)
    scaled_length = est_length / float(scale.mean())
    origin_xy = np.array(roi[:2], dtype=float)

    arena_mask = None
    if raw_scene_mask is not None:
        arena_mask = cv.resize(
            raw_scene_mask.astype(np.uint8), dims, interpolation=cv.INTER_NEAREST
        )
        del raw_scene_mask

    if scene_gray is not None and not need_stab and threshold is None:
        scene_gray = _resize_samples(scene_gray, dims)
    else:
        scene_gray = None

    photo_stride = 1
    if not no_html and 0 < max_photos < total_est < 10_000_000:
        photo_stride = int(np.ceil(total_est / max_photos))
    view_ratio = min(1.0, 440 / max(1, max(view[0], view[1])))

    # Cap each double-buffer allocation to <=2.2 MB so streaming stays <100 MB even at 300x300+.
    if est_n == 1 and overlap > 4:
        overlap = 4
    if bed is not None:
        # Link compact, unordered observations once, after the last block.
        overlap = 0
    max_buf_frames = max(24, 1_400_000 // max(1, dims[0] * dims[1]))
    chunk_size = min(chunk_size, max(24, max_buf_frames - overlap))
    if W >= 1000 and chunk_size > 30:
        chunk_size = 30
    elif chunk_size > 36:
        chunk_size = 36

    stab = IncrementalStabilizer(W, H, work_max_side=320) if need_stab else None
    photos = []
    pos_chunks, k_chunks, gap_chunks, check_chunks = [], [], [], []
    shape_chunks, cue_chunks, box_chunks = [], [], []
    tone_chunks = []
    previous_gray = None
    bedding_mod = radial_mod = None
    bed_length = None
    if bed is not None:
        import bedding as bedding_mod
        import radial_pose as radial_mod
        bed_length = radial_mod.bedding_length(bed, dims[::-1])

    tail_pos = None
    tail_shades = None
    cached_params = None
    pose_calibration = None
    reid_bank = None
    mode_used = 'mixed' if dual else ('fixed' if threshold is not None else 'adaptive')

    use_pipeline = (os.cpu_count() or 1) > 2 and not need_stab
    read_img = None

    def _read_one_raw(buf_dst, start_gidx):
        nonlocal photo_stride, read_img
        n_new = 0
        gidx = start_gidx
        while n_new < chunk_size:
            ok, read_img = cap.read(read_img if stab is None else None)
            if not ok:
                break
            frame = read_img
            if stab is not None:
                if frame.ndim == 2:
                    frame = frame_to_gray(frame, H, W)
                frame = stab.step(frame)
            _gray_crop(frame, roi, buf_dst[n_new], is_light)
            # Some containers omit or underestimate the frame count. Keep
            # the same uniform replay grid without buffering all the photos.
            if not no_html and 0 < max_photos <= len(photos) and gidx % photo_stride == 0:
                del photos[1::2]
                photo_stride *= 2
            if not no_html and gidx % photo_stride == 0:
                pv = frame[top:bottom, left:right]
                if view_ratio < 1.0:
                    pv = cv.resize(pv, None, fx=view_ratio, fy=view_ratio, interpolation=cv.INTER_LINEAR)
                _, jpg = cv.imencode('.jpg', pv, [cv.IMWRITE_JPEG_QUALITY, 82])
                photos.append(base64.b64encode(jpg).decode('ascii'))
            n_new += 1
            gidx += 1
        return n_new, gidx

    work_buf = np.empty((chunk_size + overlap, dims[1], dims[0]), dtype=np.uint8)
    next_buf = np.empty_like(work_buf) if use_pipeline else work_buf
    reader = _ChunkReader(_read_one_raw) if use_pipeline else None
    global_idx = 0
    ov = 0

    # Match read() across HTML and --no-html so CSV tables stay byte-identical;
    # width_hint=W caps >=1000px videos at 1 FFmpeg decode thread (<100 MB RSS).
    _trim_heap()
    cap = open_capture(video, width_hint=W)
    try:
        has_pending = False
        if reader is not None:
            reader.submit(work_buf, global_idx)
            has_pending = True
        while True:
            if has_pending:
                n_new, global_idx = reader.result()
                has_pending = False
            else:
                n_new, global_idx = _read_one_raw(work_buf[ov:], global_idx)
            if n_new == 0:
                break

            work_len = ov + n_new
            if work_len < 2 and not pos_chunks:
                raise ValueError('decode')
            work_gray = work_buf[:work_len]
            ov_next = min(overlap, work_len)
            # Only prefetch one chunk. Its prefix is reserved for the denoised overlap.
            if reader is not None and n_new == chunk_size:
                reader.submit(next_buf[ov_next:], global_idx)
                has_pending = True

            if ov > 0 and tail_pos is not None:
                seed_centers = tail_pos[0]
                seed_shades = tail_shades
            else:
                seed_centers = None
                seed_shades = None

            denoise_if_noisy(work_gray[ov:])

            if bed is not None:
                pos_c, k_c, gap_c, check_c, bodies_c, meta_c = bedding_mod.observe(work_gray, bed)
                tone_chunks.append(meta_c['signature'])
            else:
                pos_c, k_c, gap_c, check_c, bodies_c, meta_c = track(
                    work_gray,
                    n=est_n,
                    threshold=threshold,
                    body_length=scaled_length,
                    arena_mask=arena_mask,
                    dual=dual,
                    init_centers=seed_centers,
                    init_shades=seed_shades,
                    precomputed_params=cached_params,
                    scene_gray=scene_gray,
                    fps=fps,
                    reid_bank=reid_bank,
                    allow_texture=allow_tex,
                    return_meta=True,
                )
            scene_gray = None
            if cached_params is None and '_params' in meta_c:
                cached_params = meta_c['_params']
                pose_calibration = _radial_calibration(meta_c)
                _trim_heap()
            if '_reid_bank' in meta_c and meta_c['_reid_bank'] is not None:
                reid_bank = meta_c['_reid_bank']
            mode_used = meta_c.get('mode', mode_used)
            cur_shades = np.array(meta_c.get('mouse_shades', [-50.0] * est_n), dtype=float)

            # Align track order using the overlap, then splice at its midpoint.
            if ov > 0 and tail_pos is not None:
                half = max(1, ov // 2)
                delta = tail_pos[:half, :, None] - pos_c[:half, None, :]
                cost = np.linalg.norm(delta, axis=-1).mean(axis=0).astype(float, copy=False)
                del delta
                if dual and tail_shades is not None:
                    shades = np.abs(tail_shades[:, None] - cur_shades[None, :])
                    cost += 0.35 * np.where(np.isfinite(shades), shades, 0.0)
                _, cols = linear_sum_assignment(cost)
                if not np.array_equal(cols, np.arange(est_n)):
                    pos_c = pos_c[:, cols]
                    k_c = k_c[:, cols]
                    gap_c = gap_c[:, cols]
                    check_c = check_c[:, cols]
                    bodies_c = [[row[j] for j in cols] for row in bodies_c]
                    cur_shades = cur_shades[cols]
                    if reid_bank is not None:
                        reid_bank = [reid_bank[j] for j in cols]
                trim = ov - half
                if trim > 0 and pos_chunks and len(pos_chunks[-1]) > trim:
                    pos_chunks[-1] = pos_chunks[-1][:-trim]
                    k_chunks[-1] = k_chunks[-1][:-trim]
                    gap_chunks[-1] = gap_chunks[-1][:-trim]
                    check_chunks[-1] = check_chunks[-1][:-trim]
                    shape_chunks[-1] = shape_chunks[-1][:-trim]
                    cue_chunks[-1] = cue_chunks[-1][:-trim]
                    box_chunks[-1] = box_chunks[-1][:-trim]
                    keep_start = half
                else:
                    keep_start = ov
            else:
                keep_start = 0

            mouse_light = [bool(s > 15.0) for s in cur_shades] if dual else None
            keep = slice(keep_start, None)
            if bed is not None:
                cues = radial_mod.observe_bedding(
                    work_gray, bodies_c, pos_c, meta_c, bed_length, previous_gray
                )
                previous_gray = work_gray[-1].copy()
                shape = np.full((*k_c.shape, 3, 2), np.nan, dtype=np.float32)
            else:
                shape, cues = observe(
                    work_gray[keep], bodies_c[keep], k_c[keep], check_c[keep], mouse_light,
                    dtype=np.float32, centers=pos_c[keep], calibration=pose_calibration,
                )
            box_chunks.append(_body_boxes(bodies_c[keep], k_c[keep]))
            shape_chunks.append(shape)
            cue_chunks.append(cues)
            pos_chunks.append(pos_c[keep].astype(np.float32, copy=True))
            k_chunks.append(k_c[keep].astype(np.uint8, copy=True))
            gap_chunks.append(gap_c[keep].astype(np.float32, copy=True))
            check_chunks.append(check_c[keep].copy())

            next_buf[:ov_next] = work_gray[work_len - ov_next:]
            work_buf, next_buf = next_buf, work_buf
            ov = ov_next
            tail_pos = pos_c[work_len - ov_next:].copy()
            if tail_shades is None:
                tail_shades = cur_shades.copy()
            else:
                tail_shades = 0.7 * tail_shades + 0.3 * cur_shades
            del work_gray, bodies_c, shape, cues, pos_c, k_c, gap_c, check_c
            if n_new < chunk_size:
                break
    finally:
        if reader is not None:
            reader.shutdown()
        cap.release()
        read_img = None
        del work_buf, next_buf
        _trim_heap()

    if not pos_chunks:
        raise ValueError('decode')

    pos = np.concatenate(pos_chunks, axis=0)
    k = np.concatenate(k_chunks, axis=0)
    gap = np.concatenate(gap_chunks, axis=0)
    check = np.concatenate(check_chunks, axis=0)
    del pos_chunks, k_chunks, gap_chunks, check_chunks
    shape = np.concatenate(shape_chunks)
    del shape_chunks
    cues = np.concatenate(cue_chunks)
    del cue_chunks
    boxes = np.concatenate(box_chunks)
    if est_n > 1 and not dual and threshold is None and len(box_chunks) > 1:
        # Recheck only encounters whose evidence spans more than one block.
        chunks = np.repeat(np.arange(len(box_chunks)), list(map(len, box_chunks)))
        area = np.nan_to_num(boxes[..., 4])
        relink_chunks(pos, k, gap, check, area, chunks, scaled_length, shape, cues, boxes)
        del chunks, area
    del box_chunks
    if bed is not None:
        bedding_mod.link(bed, fps, np.concatenate(tone_chunks), pos, boxes, k, gap, check, shape, cues)
        radial_mod.steer(cues, pos, bed_length)
    radial_length = pose_calibration[0] if pose_calibration is not None else bed_length
    z = resolve(shape, cues, pos, k, check, fps, origin_xy, radial_length)
    del shape, cues
    _restore_coordinates(pos, gap, z, scale, origin_xy)

    final_length = float(np.clip(est_length, 8.0, 400.0))
    if cm_per_px is None and arena_cm is not None and arena_cm > 0:
        cm_per_px = float(arena_cm) / float(roi[2])

    b = analyze(
        pos,
        fps,
        check,
        final_length,
        roi=roi,
        cm_per_px=cm_per_px,
        center_frac=center_frac,
        sizes=k,
    )
    total_frames = len(pos)
    data = export(
        out,
        pos,
        k,
        gap,
        check,
        b,
        z,
        fps,
        photos,
        [left, top],
        final_length,
        boxes=boxes, scale=scale, roi=roi,
        arena_cm=arena_cm,
        replay_stride=photo_stride,
        build_json=not no_html,
        radial=pose_calibration is not None,
    )
    data['view'] = view
    data['roi'] = list(roi)
    data['meta'] = {
        'coat': detected_coat,
        'count': int(est_n),
        'length': round(final_length, 1),
        'mode': mode_used,
        'auto_roi': auto_roi_flag,
        'stabilized': bool(need_stab),
        'streamed': True,
        'total_frames': int(total_frames),
        'native_fps': float(fps),
        'photo_stride': int(photo_stride),
    }
    if pose_calibration is not None:
        data['meta']['radial'] = dict(size=dims, calibration=pose_calibration)
    return data


def process(
    video,
    roi=None,
    count=None,
    threshold=None,
    length=None,
    out=Path('results'),
    *,
    light=None,
    coat=None,
    short=False,
    arena_cm=None,
    cm_per_px=None,
    center_frac=0.5,
    stabilize=True,
    stream=None,
    no_html=False,
):
    """Run full tracking, pose, physical/zone stats, and ethogram extraction."""
    if short and count is not None and count > 64:
        raise ValueError('area')
    if not short:
        if stream is None:
            total, _, _, _ = _video_info(video)
            stream = not 0 < total <= 600
        if stream:
            return process_stream(
                video,
                roi,
                count,
                threshold,
                length,
                out,
                coat=coat,
                light=light,
                arena_cm=arena_cm,
                cm_per_px=cm_per_px,
                center_frac=center_frac,
                stabilize=stabilize,
                no_html=no_html,
            )

    coat_override = _resolve_coat_override(coat, light)
    auto_roi_flag = False
    raw_scene_mask = None
    detected_coat = coat_override
    est_scene_length = length
    est_scene_count = count
    need_stab = False
    allow_tex = True
    bed = None
    work_side = 224

    if roi is None:
        scene = inspect_scene(video, roi=None, coat=coat_override, return_mask=True, short=short)
        if threshold is None and count in (None, scene['count']):
            bed = scene.get('_bedding')
        work_side = _working_side(scene)
        roi = tuple(scene['roi'])
        if detected_coat is None:
            detected_coat = scene['coat']
        if est_scene_length is None:
            est_scene_length = scene.get('length')
        if est_scene_count is None:
            est_scene_count = scene.get('count')
            # Preserve a reliable multi-frame count when the local histogram
            # splits occluded bodies. Otherwise estimate again at tracking scale.
            count = scene.get('_reliable_count')
            if short and est_scene_count is not None and est_scene_count > 64:
                raise ValueError('area')
        need_stab = bool(stabilize and scene.get('stabilized'))
        allow_tex = bool(scene.get('_has_texture') or not need_stab)
        auto_roi_flag = bool(scene.get('auto_roi'))
        raw_scene_mask = scene.get('arena_mask')
        del scene
        _trim_heap()
    elif stabilize:
        if short:
            # Motion probing also decodes full-size frames.
            _check_short_video(*_video_info(video))
        need_stab, _ = probe_camera_motion(video, work_max_side=320)

    is_light = detected_coat == 'light'
    gray, fps, photos, origin, view, valid_fov, chroma = read(
        video,
        roi,
        bool(is_light),
        short,
        stabilize=need_stab,
        return_valid=True,
        need_photos=not no_html,
        est_length=est_scene_length,
        work_side=work_side,
        need_chroma=bool(est_scene_count is None or est_scene_count >= 2),
    )
    denoise_if_noisy(gray)
    if detected_coat is None:
        detected_coat = detect_coat_from_gray(gray)
        if detected_coat == 'light':
            np.subtract(255, gray, out=gray)
    dual = detected_coat == 'mixed'

    if short and threshold is not None and (count is None or count > 1):
        foreground = 0
        for i in range(len(gray)):
            foreground += np.count_nonzero(gray[i] < threshold)
            if foreground > 3_000_000:
                raise ValueError('track')

    arena_mask = None
    if raw_scene_mask is not None:
        arena_mask = cv.resize(raw_scene_mask.astype(np.uint8), (gray.shape[2], gray.shape[1]), interpolation=cv.INTER_NEAREST)
        del raw_scene_mask
    if valid_fov is not None and not valid_fov.all():
        arena_mask = (arena_mask & valid_fov) if arena_mask is not None else valid_fov
    del valid_fov

    dims = gray.shape[1:][::-1]
    scale = np.array(roi[2:]) / np.array(dims)
    scaled_length = (float(length) / float(scale.mean())) if length else None

    if bed is not None:
        import bedding as bedding_mod
        pos, k, gap, check, bodies, meta = bedding_mod.observe(gray, bed)
    else:
        pos, k, gap, check, bodies, meta = track(
            gray,
            n=count,
            max_count=64 if short else None,
            threshold=threshold,
            body_length=scaled_length,
            arena_mask=arena_mask,
            dual=dual,
            chroma=chroma,
            fps=fps,
            allow_texture=allow_tex,
            return_meta=True,
        )
    del arena_mask, chroma

    origin_xy = np.array(roi[:2])
    mouse_light = [bool(s > 15.0) for s in meta.get('mouse_shades', [])] if dual else None
    pose_calibration = _radial_calibration(meta)
    boxes = _body_boxes(bodies, k)
    if bed is not None:
        import radial_pose as radial_mod
        bed_length = radial_mod.bedding_length(bed, gray.shape[1:])
        cues = radial_mod.observe_bedding(gray, bodies, pos, meta, bed_length)
        bedding_mod.link(bed, fps, meta['signature'], pos, boxes, k, gap, check, cues)
        radial_mod.steer(cues, pos, bed_length)
        shape = np.full((*k.shape, 3, 2), np.nan, dtype=np.float32)
        z = resolve(shape, cues, pos, k, check, fps, origin_xy, bed_length)
    else:
        z = posture(gray, bodies, pos, k, check, fps, origin_xy, mouse_light=mouse_light, calibration=pose_calibration)
    del gray, bodies
    _trim_heap()
    _restore_coordinates(pos, gap, z, scale, origin_xy)

    final_length = float(length) if length else float(meta['length']) * float(scale.mean())
    final_length = float(np.clip(final_length, 8.0, 400.0))
    if cm_per_px is None and arena_cm is not None and arena_cm > 0:
        cm_per_px = float(arena_cm) / float(roi[2])

    b = analyze(
        pos,
        fps,
        check,
        final_length,
        roi=roi,
        cm_per_px=cm_per_px,
        center_frac=center_frac,
        sizes=k,
    )
    data = export(
        out,
        pos,
        k,
        gap,
        check,
        b,
        z,
        fps,
        photos,
        origin,
        final_length,
        boxes=boxes, scale=scale, roi=roi,
        arena_cm=arena_cm,
        build_json=not no_html,
        radial=pose_calibration is not None,
    )
    total_frames = int(len(pos))
    del pos, k, gap, check, b, z, boxes
    data['view'] = view
    data['roi'] = list(roi)
    data['meta'] = {
        'coat': detected_coat,
        'count': int(meta['count']),
        'length': round(final_length, 1),
        'mode': meta['mode'],
        'auto_roi': auto_roi_flag,
        'stabilized': bool(need_stab),
        'streamed': False,
        'total_frames': total_frames,
        'native_fps': float(fps),
    }
    if pose_calibration is not None:
        data['meta']['radial'] = dict(size=dims, calibration=pose_calibration)
    return data


def _parse_cli(argv):
    """Zero-dependency CLI parser matching all run.py flags without importing argparse (~3.5 MB RAM)."""
    opts = dict(
        video=Path('input.mp4'),
        roi=None,
        count=None,
        coat='auto',
        threshold=None,
        length=None,
        arena_cm=None,
        center_frac=0.5,
        no_stabilize=False,
        stream=False,
        no_html=False,
        out=Path('results'),
        mp4=False,
    )
    usage = (
        'usage: run.py [video] [--roi X Y W H] [--count N] [--coat {auto,dark,light,mixed}] '
        '[--threshold T] [--length L] [--arena-cm CM] [--center-frac F] [--no-stabilize] '
        '[--stream] [--no-html] [--out DIR] [--mp4]'
    )

    def fail(msg):
        sys.stderr.write(f'{usage}\nrun.py: error: {msg}\n')
        raise SystemExit(2)

    pos_seen = False
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok in ('-h', '--help'):
            print(f'{__doc__}\n\n{usage}')
            raise SystemExit(0)
        val = None
        if tok.startswith('--') and '=' in tok:
            tok, val = tok.split('=', 1)
        if tok == '--no-stabilize':
            opts['no_stabilize'] = True
        elif tok == '--stream':
            opts['stream'] = True
        elif tok == '--no-html':
            opts['no_html'] = True
        elif tok == '--mp4':
            opts['mp4'] = True
        elif tok == '--roi':
            if i + 4 >= n:
                fail('--roi expects 4 integers: X Y W H')
            try:
                opts['roi'] = [int(argv[i + j]) for j in range(1, 5)]
            except ValueError:
                fail('--roi values must be integers')
            i += 4
        elif tok in ('--count', '--coat', '--threshold', '--length', '--arena-cm', '--center-frac', '--out'):
            if val is None:
                if i + 1 >= n:
                    fail(f'{tok} expects a value')
                i += 1
                val = argv[i]
            try:
                if tok == '--count':
                    opts['count'] = int(val)
                elif tok == '--coat':
                    if val not in ('auto', 'dark', 'light', 'mixed'):
                        fail(f'invalid --coat: {val}')
                    opts['coat'] = val
                elif tok == '--threshold':
                    opts['threshold'] = int(val)
                elif tok == '--length':
                    opts['length'] = float(val)
                elif tok == '--arena-cm':
                    opts['arena_cm'] = float(val)
                elif tok == '--center-frac':
                    opts['center_frac'] = float(val)
                elif tok == '--out':
                    opts['out'] = Path(val)
            except ValueError:
                fail(f'invalid value for {tok}: {val}')
        elif tok.startswith('-'):
            fail(f'unrecognized argument: {tok}')
        elif not pos_seen:
            opts['video'] = Path(tok)
            pos_seen = True
        else:
            fail(f'unrecognized argument: {tok}')
        i += 1
    if opts['length'] is not None and opts['length'] <= 0:
        fail('Use a positive body length.')
    if opts['arena_cm'] is not None and opts['arena_cm'] <= 0:
        fail('Use a positive arena width in cm.')
    if opts['threshold'] is not None and not 0 < opts['threshold'] < 256:
        fail('Use a gray threshold between 1 and 255.')
    if opts['count'] is not None and opts['count'] < 1:
        fail('Mouse count must be at least 1.')
    return opts


def main():
    args = _parse_cli(sys.argv[1:])
    cv.setNumThreads(min(2, os.cpu_count() or 1))
    data = process(
        args['video'],
        args['roi'],
        args['count'],
        args['threshold'],
        args['length'],
        args['out'],
        coat=None if args['coat'] == 'auto' else args['coat'],
        arena_cm=args['arena_cm'],
        center_frac=args['center_frac'],
        stabilize=not args['no_stabilize'],
        stream=True if args['stream'] else None,
        no_html=args['no_html'],
    )
    out = args['out']
    meta = data.get('meta', {})
    frames = meta.get('total_frames', len(data['photos']))
    fps = meta.get('native_fps', data['fps'])
    n = len(data['ids'])
    if not args['no_html'] and data['photos']:
        template = Path(__file__).with_name('viewer.html').read_text()
        head, tail = template.split('/*RESULTS*/null')
        with (out / 'MouTrace.html').open('w', encoding='utf-8') as html:
            html.write(head)
            json.dump(data, html, allow_nan=False, separators=(',', ':'))
            html.write(tail)
    stab_tag = ', stabilized' if meta.get('stabilized') else ''
    stream_tag = f', streamed (HTML stride={meta.get("photo_stride", 1)})' if meta.get('streamed') else ''
    cal_tag = f', {data["cm_per_px"]:.4f} cm/px' if data.get('cm_per_px') else ''
    total_review = sum(row['review_frames'] for row in data.get('summary', []))
    print(
        f'{frames} frames at {fps:g} fps · {n} tracks (roi={data["roi"]}, coat={meta.get("coat")}, '
        f'L={data["length"]:g} px, mode={meta.get("mode")}{stab_tag}{cal_tag}{stream_tag}) · {total_review} positions flagged for review'
    )
    for row in data.get('summary', []):
        dist_txt = 'distance unavailable'
        if row['distance_px'] is not None:
            dist_txt = f'{row["distance_px"]:.1f} px'
            if row['distance_cm'] is not None:
                dist_txt = f'{row["distance_cm"]:.1f} cm ({dist_txt})'
        center = f'{row["center_pct"]:.1f}%' if row['center_pct'] is not None else 'unavailable'
        print(
            f'{row["id"]} {dist_txt} · low/move/fast ({row["immobile_s"]:.2f}/{row["moving_s"]:.2f}/{row["fast_s"]:.2f} s) '
            f'· center {center} ({row["center_entries"]} entries)'
        )
    if args['mp4'] and not args['no_html'] and data['photos']:
        movie(args['out'], len(data['photos']), data['fps'])


if __name__ == '__main__':
    main()
