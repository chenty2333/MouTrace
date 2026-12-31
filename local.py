"""Serve MouTrace on loopback, or package the self-contained demo and public assets."""

import argparse
import base64
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs
from wsgiref.util import FileWrapper

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
ADDRESS = ("127.0.0.1", 8765)
LOCAL = f"http://{ADDRESS[0]}:{ADDRESS[1]}"
LIMIT = 10_000_000
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/demo.json": ("demo.json", "application/json"),
}


def assets(demo, offline=False):
    # The offline HTML embeds this JSON inside a script tag.
    demo = (
        json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        .replace("<", r"\u003c")
        .encode()
    )
    parts = ["vendor/mp4-muxer.js", "app.js", "player.js", "studio.js", "actions.js"]
    js = "\n".join((WEB / file).read_text() for file in parts)
    logo = (WEB / "mouse.webp").read_bytes()
    image = "data:image/webp;base64," + base64.b64encode(logo).decode()
    if offline:
        script = f"<script>let demo={demo.decode()};const endpoint='{LOCAL}';\n{js}</script>"
    else:
        script = '<script src="/app.js?v=7" defer></script>'
    html = (WEB / "index.html").read_text().replace("/*THEME*/", (WEB / "style.css").read_text())
    return {
        "index.html": html.replace("__MOUSE__", image).replace("<!--APP-->", script).encode(),
        "app.js": ("'use strict';\nlet demo=null;const endpoint='';\n" + js).encode(),
        "demo.json": demo,
    }


def _opt_int(raw, lo, hi):
    if raw in ("", "auto", "0"):
        return None
    val = int(raw)
    if not lo <= val <= hi:
        raise ValueError("crop")
    return val


def _opt_float(raw, lo, hi):
    if raw in ("", "auto", "0"):
        return None
    val = float(raw)
    if not math.isfinite(val) or not lo <= val <= hi:
        raise ValueError("crop")
    return val


def parse_options(query):
    args = parse_qs(query, max_num_fields=10, keep_blank_values=True)
    box_raw = args.get("box", ["auto"])[0]
    if box_raw in ("", "auto"):
        roi = None
    else:
        roi = tuple(map(int, box_raw.split(",")))
        if len(roi) != 4 or min(roi[:2]) < 0 or min(roi[2:]) < 48 or max(roi) > 8192:
            raise ValueError("crop")

    count = _opt_int(args.get("count", ["auto"])[0], 1, 64)
    threshold = _opt_int(args.get("threshold", ["auto"])[0], 1, 254)
    length = _opt_float(args.get("length", ["auto"])[0], 5.0, 300.0)
    arena_cm = _opt_float(args.get("arena_cm", ["auto"])[0], 1.0, 500.0)
    coat = args.get("coat", ["auto"])[0]
    if coat not in ("auto", "light", "dark", "mixed"):
        raise ValueError("crop")
    return {
        "roi": roi,
        "count": count,
        "threshold": threshold,
        "length": length,
        "coat": None if coat == "auto" else coat,
        "arena_cm": arena_cm,
    }


FFMPEG_SAFE_OPTS = (
    "protocol_whitelist;file|format_whitelist;"
    "mov,mp4,m4a,3gp,3g2,mj2,avi,matroska,webm,asf,mpeg,mpegvideo,mpegts,flv,ogg,h264,hevc,mjpeg"
)


def _is_video_magic(head):
    """Fast container magic-byte filter allowing common video formats while blocking non-video."""
    if len(head) < 12:
        return False
    # MP4 / MOV / M4V / 3GP / QuickTime atoms
    if head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
        return True
    # AVI (RIFF....AVI )
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return True
    # Matroska (.mkv) / WebM
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return True
    # ASF / WMV
    if head[:8] == b"\x30\x26\xb2\x75\x8e\x66\xcf\x11":
        return True
    # FLV / OGG
    if head[:3] == b"FLV" or head[:4] == b"OggS":
        return True
    # MPEG-PS (.mpg/.mpeg) or raw H.264/HEVC Annex-B
    if (
        head[:4] in (b"\x00\x00\x01\xba", b"\x00\x00\x01\xb3", b"\x00\x00\x00\x01")
        or head[:3] == b"\x00\x00\x01"
    ):
        return True
    # MPEG-TS (.ts/.m2ts) sync bytes at 188- or 192-byte packet intervals
    if (len(head) >= 189 and head[0] == 0x47 and head[188] == 0x47) or (
        len(head) >= 197 and head[4] == 0x47 and head[196] == 0x47
    ):
        return True
    # MJPEG stream
    return head[:3] == b"\xff\xd8\xff"


def accepts_gzip(value):
    for item in value.lower().split(","):
        encoding, _, params = item.strip().partition(";")
        if encoding.strip() == "gzip":
            if not params:
                return True
            try:
                return float(params.strip().removeprefix("q=")) > 0
            except ValueError:
                return False
    return False


def run_worker(source, size, options, output, compressed):
    # Only the worker's anonymous output file survives until the end of the
    # response. Remove the upload and every intermediate before sending it.
    with tempfile.TemporaryDirectory(prefix="moutrace-") as tmp:
        with (Path(tmp) / "clip.bin").open("w+b") as clip:
            while size:
                chunk = source.read(min(size, 256 * 1024))
                if not chunk:
                    return 415, b"decode"
                clip.write(chunk)
                size -= len(chunk)
            clip.seek(0)
            if not _is_video_magic(clip.read(256)):
                return 415, b"decode"
        try:
            job = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "analyze_clip.py"),
                    json.dumps(options),
                    "gzip" if compressed else "identity",
                ],
                cwd=tmp,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.DEVNULL,
                timeout=25 if options is None else 60,
                env={
                    **os.environ,
                    "PYTHONIOENCODING": "utf-8",
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MOUTRACE_DECODE_THREADS": "1",
                    "MALLOC_ARENA_MAX": "2",
                    "MALLOC_MMAP_THRESHOLD_": "131072",
                    "OPENCV_FFMPEG_CAPTURE_OPTIONS": FFMPEG_SAFE_OPTS,
                },
            )
        except subprocess.TimeoutExpired:
            return 422, b"timeout"
        length = output.tell()
        output.seek(0)
        if job.returncode or not length:
            code = output.read(16).strip()
            return 422, code if code in (b"duration", b"area", b"decode", b"crop") else b"track"
        return 200, length


class Application:
    def __init__(self, files, hostname):
        self.public = bool(hostname)
        self.origin = "https://" + hostname if hostname else LOCAL
        self.host = self.origin.split("://")[1]
        self.lock = threading.Lock()
        self.recent = {}
        self.assets = {
            route: (mime, files[name], gzip.compress(files[name], compresslevel=5))
            for route, (name, mime) in FILES.items()
        }

    def __call__(self, env, start):
        route, method = env["PATH_INFO"], env["REQUEST_METHOD"]
        origin = env.get("HTTP_ORIGIN")
        headers = [
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"),
            (
                "Content-Security-Policy",
                (
                    "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; "
                    "connect-src 'self'; img-src data:; media-src blob:; frame-ancestors 'none'; base-uri 'none'"
                ),
            ),
        ]

        def reply(status, body=b"", mime="text/plain; charset=utf-8", cache="no-store"):
            headers.extend([("Cache-Control", cache), ("Content-Type", mime)])
            if status != 204:
                headers.append(("Content-Length", str(len(body))))
            start(f"{status} {HTTPStatus(status).phrase}", headers)
            return [] if method == "HEAD" else [body]

        if env.get("HTTP_HOST") != self.host:
            return reply(400)
        if self.public and env.get("HTTP_X_FORWARDED_PROTO") == "http":
            headers.append(("Location", self.origin + "/"))
            return reply(308)
        if route in self.assets and method in ("GET", "HEAD"):
            mime, body, compressed = self.assets[route]
            headers.append(("Vary", "Accept-Encoding"))
            if accepts_gzip(env.get("HTTP_ACCEPT_ENCODING", "")):
                headers.append(("Content-Encoding", "gzip"))
                body = compressed
            cache = "public, max-age=3600" if self.public and route == "/demo.json" else "no-cache"
            return reply(200, body, mime, cache)
        if route not in ("/analyze", "/inspect"):
            return reply(404)
        if not self.public and origin == "null":
            headers.append(("Access-Control-Allow-Origin", "null"))
            if method == "OPTIONS":
                headers.extend(
                    [
                        ("Access-Control-Allow-Headers", "Content-Type, X-MouTrace"),
                        ("Access-Control-Allow-Methods", "POST"),
                    ]
                )
                return reply(204)
        elif origin != self.origin:
            return reply(403)
        if method != "POST" or env.get("HTTP_X_MOUTRACE") != "clip":
            return reply(403)
        if env.get("CONTENT_TYPE") != "application/octet-stream":
            return reply(415, b"decode")
        try:
            size = int(env.get("CONTENT_LENGTH") or "0")
            if not 0 < size < LIMIT:
                return reply(413, b"size")
            options = parse_options(env["QUERY_STRING"]) if route == "/analyze" else None
        except (KeyError, ValueError):
            return reply(400, b"crop")
        if not self.lock.acquire(blocking=False):
            return reply(429, b"busy")
        try:
            if self.public:
                now = time.monotonic()
                client = env.get("HTTP_CF_CONNECTING_IP", env["REMOTE_ADDR"])
                self.recent = {ip: times for ip, times in self.recent.items() if times[-1] > now - 60}
                times = [t for t in self.recent.get(client, []) if t > now - 60]
                if len(times) >= 16:
                    return reply(429, b"busy")
                self.recent[client] = times + [now]
            compressed = accepts_gzip(env.get("HTTP_ACCEPT_ENCODING", ""))
            with ExitStack() as cleanup:
                result = cleanup.enter_context(tempfile.TemporaryFile())
                status, payload = run_worker(env["wsgi.input"], size, options, result, compressed)
                if status != 200:
                    return reply(status, payload)
                headers.extend(
                    [
                        ("Content-Length", str(payload)),
                        ("Content-Type", "application/json"),
                        ("Vary", "Accept-Encoding"),
                        ("Cache-Control", "no-store"),
                    ]
                )
                if compressed:
                    headers.append(("Content-Encoding", "gzip"))
                start("200 OK", headers)
                response = env.get("wsgi.file_wrapper", FileWrapper)(result, 128 * 1024)
                cleanup.pop_all()  # The WSGI server closes the wrapper, including on disconnect.
                return response
        finally:
            self.lock.release()


def _builtin_demo(folder):
    """Generate a lightweight synthetic 3-mouse clip when input.mp4 is not present."""
    import cv2 as cv
    import numpy as np

    clip = folder / "demo.mp4"
    w, h, frames, fps = 320, 320, 45, 15.0
    writer = cv.VideoWriter(str(clip), cv.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    bg = np.full((h, w, 3), 228, dtype=np.uint8)
    cv.rectangle(bg, (18, 18), (w - 18, h - 18), (195, 198, 200), 3)
    specs = [
        (110.0, 105.0, 52.0, 38.0, 0.0, 1.0),
        (210.0, 140.0, 48.0, 55.0, 2.1, -0.9),
        (155.0, 225.0, 58.0, 34.0, 4.2, 1.15),
    ]
    for t in range(frames):
        img = bg.copy()
        u = 2.0 * np.pi * t / frames
        for cx, cy, rx_o, ry_o, ph, freq in specs:
            x = cx + rx_o * np.cos(freq * u + ph)
            y = cy + ry_o * np.sin(freq * u + ph)
            dx = -rx_o * freq * np.sin(freq * u + ph)
            dy = ry_o * freq * np.cos(freq * u + ph)
            ang = float(np.degrees(np.arctan2(dy, dx)))
            rad = np.radians(ang)
            t0 = (round(x - np.cos(rad) * 16), round(y - np.sin(rad) * 16))
            t1 = (round(x - np.cos(rad) * 34), round(y - np.sin(rad) * 34))
            cv.line(img, t0, t1, (82, 82, 86), 2, cv.LINE_AA)
            cv.ellipse(
                img, (round(x), round(y)), (18, 9), ang, 0, 360, (36, 36, 40), -1, cv.LINE_AA
            )
        writer.write(cv.GaussianBlur(img, (3, 3), 0.5))
    writer.release()
    return clip


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--export", type=Path, help="Write the offline example page")
    group.add_argument("--build", type=Path, help="Prepare public assets without the full source video")
    group.add_argument("--hostname", help="Serve prebuilt files through a local tunnel")
    args = cli.parse_args()
    if args.hostname:
        files = {name: (ROOT / "public" / name).read_bytes() for name, _ in FILES.values()}
    else:
        from analyze_clip import analyze

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sample = ROOT / "input.mp4"
            if sample.is_file():
                demo = analyze(sample, folder)
            else:
                demo = analyze(_builtin_demo(folder), folder, (24, 24, 272, 272), 3, light=False)
        files = assets(demo, bool(args.export))
        if args.export:
            args.export.write_bytes(files["index.html"])
            return
        if args.build:
            args.build.mkdir(parents=True, exist_ok=True)
            for name, data in files.items():
                (args.build / name).write_bytes(data)
            return
    from waitress import serve

    if not args.hostname:
        print(f"MouTrace Studio running at {LOCAL}/", flush=True)
    serve(
        Application(files, args.hostname),
        host=ADDRESS[0],
        port=ADDRESS[1],
        threads=4,
        trusted_proxy=ADDRESS[0] if args.hostname else None,
        trusted_proxy_headers={"x-forwarded-proto"} if args.hostname else set(),
        max_request_body_size=LIMIT,
        max_request_header_size=32768,
        connection_limit=20,
        channel_timeout=85,
        cleanup_interval=10,
        outbuf_overflow=512 * 1024,
        expose_tracebacks=False,
    )


if __name__ == "__main__":
    main()
