"""Analyze or inspect a video in the server's temporary job directory."""

import gzip
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from arena import inspect_scene
from run import _trim_heap, process


def analyze(
    path, out, roi=None, count=None, light=None, coat=None, threshold=None, length=None, arena_cm=None
):
    cv.setNumThreads(1)
    data = process(
        path,
        roi,
        count,
        threshold,
        length,
        out,
        light=light,
        coat=coat,
        arena_cm=arena_cm,
        short=True,
    )
    data["tables"] = {p.stem: p.read_text() for p in sorted(out.glob("*.csv"))}
    return data


def main():
    cv.setNumThreads(1)
    job = Path.cwd()
    clip = job / "clip.bin"
    options = json.loads(sys.argv[1])
    try:
        if options is None:
            result = inspect_scene(clip, short=True, include_preview=True)
        else:
            result = analyze(clip, job, **options)
    except ValueError as exc:
        code = str(exc)
        print(code if code in ("duration", "area", "decode", "crop") else "track")
        return 1
    except (cv.error, ArithmeticError, RuntimeError, np.linalg.LinAlgError, MemoryError):
        return 1

    _trim_heap()
    # stdout is an anonymous file passed by the server. Stream the encoder's
    # chunks so a response never needs a second full-size string or bytes copy.
    with (
        gzip.open(sys.stdout.buffer, "wt", compresslevel=1, encoding="utf-8")
        if sys.argv[2] == "gzip"
        else sys.stdout
    ) as stream:
        json.dump(result, stream, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
