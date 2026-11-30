"""Review the exact selected interval using the final renderer's FFmpeg decoder.

Shortlisted windows are decoded once at low resolution. OCR is local, cached by
source-file identity and time, and bounded by a shared wall-time allowance.
Missing/partial inspection is explicitly reported, never certified clean.
"""
from __future__ import annotations
from io import BytesIO
import math
from pathlib import Path
import re
import shutil
import subprocess
import time

from PIL import Image, ImageOps
from .core import PipelineError

SAMPLE_STEP = .4
MAX_SAMPLES = 56
REVIEW_SECONDS = 90


def sample_points(start, seconds, still=False):
    return [float(start)] if still else [
        float(start)+i*SAMPLE_STEP for i in range(min(MAX_SAMPLES, max(1, math.ceil(seconds/SAMPLE_STEP))))]


def decode_window(path, start, seconds, still=False):
    """Use one bounded sequential FFmpeg decode, with the same seek as rendering.

    OpenCV random seeking and FFmpeg extraction need not agree for every file.
    The inspection must match the frames the renderer will actually use.
    """
    points = sample_points(start, seconds, still)
    filters = "scale=960:-2"
    if not still and seconds >= SAMPLE_STEP:
        filters = "setpts=PTS-STARTPTS,fps=5/2:round=up:start_time=0,"+filters
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-threads", "1", "-filter_threads", "1", "-ss", str(float(start)),
            "-i", str(path)]
    if not still:
        args += ["-t", str(float(seconds))]
    args += ["-an", "-vf", filters, "-frames:v", str(len(points)), "-threads", "1",
             "-q:v", "4", "-c:v", "mjpeg", "-f", "image2pipe", "-"]
    result = subprocess.run(args, capture_output=True, check=True, timeout=20)
    data = result.stdout
    offset = 0
    for point in points:
        beginning = data.find(b"\xff\xd8", offset)
        ending = data.find(b"\xff\xd9", beginning+2) if beginning >= 0 else -1
        if beginning < 0 or ending < 0:
            break
        with Image.open(BytesIO(data[beginning:ending+2])) as image:
            yield point, image.convert("RGB")
        offset = ending+2


def text_slate(picture, text):
    """Recognize sparse uppercase display lettering by layout, not review adjectives."""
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
    return flat_tiles > .60 and edges < .12




def sparse_text_lines(picture):
    """Find separate display-text rows without assuming a word or screen position."""
    import cv2
    import numpy as np
    gray = np.asarray(picture.convert("L"))
    # Bright display lettering is common on dark cards. The surrounding slate
    # gate in scene_text prevents this optional route on most ordinary scenes.
    threshold = max(160, min(225, float(np.percentile(gray, 97))))
    mask = (gray >= threshold).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    height, width = gray.shape
    boxes = []
    for x, y, w, h, area in stats[1:min(count, 2001)]:
        if (max(8, height*.035) <= h <= height*.45 and
                max(3, width*.003) <= w <= width*.24 and area >= 20):
            boxes.append((int(x), int(y), int(w), int(h)))
    groups = []
    for box in sorted(boxes, key=lambda b: b[1]+b[3]/2):
        x, y, w, h = box
        group = next((g for g in groups
                      if abs((y+h/2)-np.median([b[1]+b[3]/2 for b in g]))
                      < .45*max(h, float(np.median([b[3] for b in g])))), None)
        if group is None:
            groups.append([box])
        else:
            group.append(box)
    plausible = [g for g in groups if len(g) >= 3
                 and sum(b[2] for b in g) >= width*.12]
    for group in sorted(plausible, key=lambda g: sum(b[2]*b[3] for b in g), reverse=True)[:2]:
        x0, y0 = min(b[0] for b in group), min(b[1] for b in group)
        x1, y1 = max(b[0]+b[2] for b in group), max(b[1]+b[3] for b in group)
        padding = max(8, round((y1-y0)*.18))
        yield picture.crop((max(0, x0-padding), max(0, y0-padding),
                            min(width, x1+padding), min(height, y1+padding)))


def scene_text(picture):
    """Sparse-text fallback for graphic slates the normal paragraph mode misses."""
    import numpy as np
    from .shots import frame_text
    text = frame_text(picture)
    if len(re.findall(r"[A-Za-z]", text)) >= 5:
        return text
    gray = np.asarray(picture.convert("L").resize((320, 176)), dtype=np.float32)
    tiles = gray.reshape(11, 16, 20, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    if (float(np.mean(tiles.std(axis=1) < 10)) < .55 or
            float(np.percentile(gray, 98)-np.percentile(gray, 50)) < 35):
        return text
    command = shutil.which("tesseract")
    if not command:
        return text
    prepared = ImageOps.autocontrast(picture.convert("L"))
    if float(gray.mean()) < 127:
        prepared = ImageOps.invert(prepared)
    buffer = BytesIO()
    prepared.save(buffer, format="PNG")
    try:
        result = subprocess.run([command, "stdin", "stdout", "--psm", "11"],
                                input=buffer.getvalue(), capture_output=True, check=False, timeout=2)
        alternative = result.stdout.decode("utf-8", errors="ignore")[:4000] if result.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        alternative = ""
    best = alternative if len(re.findall(r"[A-Za-z]", alternative)) > len(re.findall(r"[A-Za-z]", text)) else text
    if len(re.findall(r"[A-Za-z]", best)) >= 5:
        return best
    # Stars, horizontal flares and mixed type sizes can defeat paragraph AND
    # sparse modes. Isolate up to two glyph rows and read them as single lines.
    for line in sparse_text_lines(picture):
        prepared = ImageOps.autocontrast(line.convert("L"))
        if float(gray.mean()) < 127:
            prepared = ImageOps.invert(prepared)
        prepared = ImageOps.expand(prepared, border=12, fill=255)
        buffer = BytesIO()
        prepared.save(buffer, format="PNG")
        try:
            result = subprocess.run([command, "stdin", "stdout", "--psm", "7"],
                                    input=buffer.getvalue(), capture_output=True, check=False, timeout=2)
            value = result.stdout.decode("utf-8", errors="ignore")[:4000] if result.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            continue
        if (re.search(r"[A-Za-z]{4,}", value) and
                len(re.findall(r"[A-Za-z]", value)) >= 5):
            return value
    return best


def clean_window(selector, path, start, seconds, *, still=False):
    from .shots import text_card_kind, matches_title_card
    path = Path(path)
    start, seconds = float(start), float(seconds)
    if not all(math.isfinite(x) for x in (start, seconds)) or start < 0 or seconds <= 0:
        return False
    report = getattr(selector, "window_review", None)
    if not isinstance(report, dict):
        report = {"decoder": "ffmpeg_selected_interval", "checked_windows": 0,
                  "partial_windows": 0, "rejected_windows": [], "unavailable_windows": 0}
        selector.window_review = report
    budget = getattr(selector, "_window_review_seconds", 0.0)
    cache = getattr(selector, "_window_ocr", None)
    if not isinstance(cache, dict):
        cache = {}
        selector._window_ocr = cache
    try:
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    except OSError:
        identity = None
    points = sample_points(start, seconds, still)
    results = getattr(selector, "_window_results", None)
    if not isinstance(results, dict):
        results = {}
        selector._window_results = results
    window_key = (str(path), identity, round(start, 3), round(seconds, 3), bool(still))
    if window_key in results:
        return results[window_key]
    bad_frames = getattr(selector, "_window_bad_frames", None)
    if not isinstance(bad_frames, dict):
        bad_frames = {}
        selector._window_bad_frames = bad_frames
    source_key = (str(path), identity)
    if any(start <= point < start+(min(seconds, .04) if still else seconds)
           for point in bad_frames.get(source_key, [])):
        results[window_key] = False
        report["known_card_blocks"] = report.get("known_card_blocks", 0)+1
        return False
    # A spent optional budget cannot erase previously established negative evidence.
    if not shutil.which("tesseract") or budget >= REVIEW_SECONDS:
        report["unavailable_windows"] += 1
        return True
    def stamp(point):
        return (str(path), round(float(point), 2), identity)
    cached = all(stamp(point) in cache for point in points)
    frames = ((point, None) for point in points) if cached else decode_window(path, start, seconds, still)
    checked = 0
    begun = time.monotonic()
    try:
        for point, picture in frames:
            mark = stamp(point)
            if mark not in cache:
                if budget + time.monotonic()-begun >= REVIEW_SECONDS:
                    break
                if picture is None:
                    continue
                # Ignore small corner branding and bottom subtitle bands.
                picture = picture.crop((0, round(picture.height*.12), picture.width, round(picture.height*.83)))
                text = scene_text(picture)
                cache[mark] = {"text": text, "slate": text_slate(picture, text)}
            saved = cache[mark]
            if not isinstance(saved, dict):
                continue
            text = saved["text"]
            checked += 1
            kind = text_card_kind(text)
            if kind is None and saved["slate"]:
                kind = "promo"
            if kind == "text":
                # Ordinary in-world documents are not automatically promotional slates.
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
                bad_frames.setdefault(source_key, []).append(float(point))
                results[window_key] = False
                return False
    except (PipelineError, OSError, RuntimeError, ValueError, TypeError, AttributeError,
            subprocess.SubprocessError):
        pass  # Optional review cannot certify unavailable frames or destroy a usable draft.
    finally:
        selector._window_review_seconds = budget + time.monotonic()-begun
    if checked == len(points):
        report["checked_windows"] += 1
        results[window_key] = True
    elif checked:
        report["partial_windows"] += 1
    else:
        report["unavailable_windows"] += 1
    return True
