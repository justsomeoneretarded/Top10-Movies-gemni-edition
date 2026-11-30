"""Inspect the actual selected interval, not just a shot's midpoint.

Local OCR only. Failed/missing OCR is recorded as unavailable; it never certifies
clean footage. Cached frame checks and a wall-time budget bound optional work.
"""
from __future__ import annotations
import math
from pathlib import Path
import shutil
import time

from .core import PipelineError


def clean_window(selector, path, start, seconds, *, still=False):
    from .shots import frame_text, get_frame, text_card_kind, matches_title_card
    import numpy as np
    path = Path(path)
    start, seconds = float(start), float(seconds)
    if not all(math.isfinite(x) for x in (start, seconds)) or start < 0 or seconds <= 0:
        return False
    report = getattr(selector, "window_review", None)
    if not isinstance(report, dict):
        report = {"checked_windows": 0, "rejected_windows": [], "unavailable_windows": 0}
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
    points = [start] if still else np.linspace(start+.04, start+max(.04, seconds-.08),
                                               min(12, max(3, math.ceil(seconds/1.2)+1)))
    checked = 0
    begun = time.monotonic()
    try:
        for point in points:
            stamp = (str(path), round(float(point), 2))
            if stamp not in cache:
                if budget + time.monotonic()-begun >= 90:
                    break
                try:
                    picture = get_frame(path, float(point))
                    # Exclude the ordinary subtitle band; retain central review/credit slates.
                    picture = picture.crop((0, 0, picture.width, round(picture.height*.83)))
                    cache[stamp] = frame_text(picture)
                except (PipelineError, OSError, RuntimeError, ValueError, TypeError, AttributeError):
                    cache[stamp] = None
            text = cache[stamp]
            if text is None:
                continue
            checked += 1
            kind = text_card_kind(text)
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
        if checked:
            report["checked_windows"] += 1
        else:
            report["unavailable_windows"] += 1
        return True
    finally:
        selector._window_review_seconds = budget + time.monotonic()-begun
