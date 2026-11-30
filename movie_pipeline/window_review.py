"""Inspect the actual selected interval, not just a shot's midpoint.

Local OCR only. Failed/missing OCR is recorded as unavailable; it never certifies
clean footage. Cached frame checks and a wall-time budget bound optional work.
"""
from __future__ import annotations
import math
from pathlib import Path
import shutil
import time
import re

from .core import PipelineError



def text_slate(picture, text):
    """Sparse uppercase display lettering on a mostly flat image is a slate.

    This uses layout/texture, not a list of review adjectives. A busy scene or
    ordinary mixed-case in-world writing does not meet these conditions.
    """
    import cv2
    import numpy as np
    words = re.findall(r"[A-Za-z]+", text)
    letters = [char for char in text if char.isalpha()]
    if (not 1 <= len(words) <= 10 or len(letters) < 5 or
            sum(char.isupper() for char in letters)/len(letters) < .85):
        return False
    gray = np.asarray(picture.convert("L").resize((320, 176)), dtype=np.float32)
    tiles = gray.reshape(11, 16, 20, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    flat_tiles = float(np.mean(tiles.std(axis=1) < 10))
    edges = float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_32F)) > 18))
    return flat_tiles > .72 and edges < .12


def clean_window(selector, path, start, seconds, *, still=False):
    from .shots import frame_text, get_frame, text_card_kind, matches_title_card
    import numpy as np
    path = Path(path)
    start, seconds = float(start), float(seconds)
    if not all(math.isfinite(x) for x in (start, seconds)) or start < 0 or seconds <= 0:
        return False
    report = getattr(selector, "window_review", None)
    if not isinstance(report, dict):
        report = {"checked_windows": 0, "partial_windows": 0, "rejected_windows": [], "unavailable_windows": 0}
        selector.window_review = report
    if not shutil.which("tesseract"):
        report["unavailable_windows"] += 1
        return True
    budget = getattr(selector, "_window_review_seconds", 0.0)
    if budget >= 90:
        report["unavailable_windows"] += 1
        return True
    cache = getattr(selector, "_window_ocr", None)
    if not isinstance(cache, dict):
        cache = {}
        selector._window_ocr = cache
    # Trailer review slates can last under a second. Midpoint/one-second
    # sampling missed them in actual exports; inspect shortlisted intervals
    # at approximately 0.4s with an explicit per-window and total-time bound.
    points = [start] if still else np.linspace(start+.04, start+max(.04, seconds-.08),
                                               min(56, max(3, math.ceil(seconds/.4)+1)))
    try:
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    except OSError:
        identity = None
    checked = 0
    begun = time.monotonic()
    try:
        for point in points:
            stamp = (str(path), round(float(point), 2), identity)
            if stamp not in cache:
                if budget + time.monotonic()-begun >= 90:
                    break
                try:
                    picture = get_frame(path, float(point))
                    # Corner channel/uploader marks and bottom subtitles are not
                    # full-screen slates. Keep the central picture/credit field.
                    picture = picture.crop((0, round(picture.height*.12), picture.width, round(picture.height*.83)))
                    text = frame_text(picture)
                    cache[stamp] = {"text": text, "slate": text_slate(picture, text)}
                except (PipelineError, OSError, RuntimeError, ValueError, TypeError, AttributeError):
                    cache[stamp] = None
            saved = cache[stamp]
            if saved is None:
                continue
            text = saved["text"]
            checked += 1
            kind = text_card_kind(text)
            if kind is None and saved["slate"]:
                kind = "promo"
            if kind == "text":
                # In-world signs, documents and ordinary subtitles are not automatically promos.
                letters = [char for char in text if char.isalpha()]
                if not letters or sum(char.isupper() for char in letters)/len(letters) < .72:
                    kind = None
            title = getattr(selector, "titles", {}).get(str(path), "")
            if title and matches_title_card(text, title):
                kind = "title"
            if kind is not None:
                report["rejected_windows"].append({"source": str(path), "start": start,
                                                    "seconds": seconds, "at": round(float(point), 3),
                                                    "kind": kind, "text": text[:240]})
                return False
        if checked == len(points):
            report["checked_windows"] += 1
        elif checked:
            report["partial_windows"] += 1
        else:
            report["unavailable_windows"] += 1
        return True
    finally:
        selector._window_review_seconds = budget + time.monotonic()-begun
