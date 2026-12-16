"""Bold channel-style text on half of the thumbnails, placed where it covers no face.

The look follows the channel's reference thumbnails: a yellow countdown number and one to three punchy
words ("10 FREAKING GOOD", "10 NON STOP FIGHT", "10 INSANE" + a red "PRISON ESCAPE" tag), heavy black
outline, soft shadow, all on ONE line sitting on the bottom edge of the picture. Faces are found on the
finished picture: the line goes bottom-centre, or bottom-left / bottom-right when a face is in the way, and
shrinks before it would touch a face; when no clear spot fits, the design stays text-free and the next
design takes the text instead.

THUMBNAIL_TEXT=off turns text off; anything else (the default) puts text on five of the ten designs.
"""
from __future__ import annotations

import os
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .render import HEIGHT, WIDTH, brand_font

YELLOW = (255, 214, 0)
RED = (222, 24, 34)
WHITE = (255, 255, 255)
TEXT_TARGET = 5          # designs with text out of ten
MARGIN = 40
MIN_UNIT, MAX_UNIT = 60, 124
EDGE = 14                # gap between the letters and the bottom edge (inside the coloured border)   # word letter height range in pixels

STOP = {"top", "the", "of", "that", "will", "from", "your", "you", "a", "an", "to", "movies", "movie", "films", "film",
        "shows", "show", "series", "tv", "on", "in", "for", "and", "with", "ever", "all", "time", "these", "this", "are",
        "is", "it", "be", "watch", "need", "must", "should", "can't", "cant", "miss", "now", "right", "best", "netflix",
        "prime", "hulu", "max", "disney", "streaming", "list", "ranked", "ranking", "new", "s"}
HYPE = {"insane", "crazy", "craziest", "brutal", "freaking", "underrated", "scariest", "wildest", "epic", "greatest",
        "mind-blowing", "mindblowing", "terrifying", "disturbing", "intense", "perfect", "legendary", "masterpiece",
        "hidden", "gems", "shocking", "unpredictable", "addictive", "bingeworthy", "binge-worthy"}
BANK = {
    "horror": ["TERRIFYING", "DON'T WATCH ALONE", "PURE NIGHTMARE", "DISTURBING", "SCARIEST"],
    "thriller": ["MIND BLOWING", "INSANE TWISTS", "FREAKING GOOD", "EDGE OF SEAT", "INSANE"],
    "action": ["NON STOP ACTION", "INSANE", "FREAKING GOOD", "BRUTAL", "EXPLOSIVE"],
    "scifi": ["MIND BLOWING", "INSANE", "FREAKING GOOD", "UNREAL", "EPIC"],
    "comedy": ["HILARIOUS", "FREAKING FUNNY", "INSANE", "NON STOP LAUGHS", "UNDERRATED"],
    "drama": ["FREAKING GOOD", "MASTERPIECE", "INSANE", "UNDERRATED", "POWERFUL"],
    "adventure": ["EPIC", "FREAKING GOOD", "INSANE", "UNDERRATED", "MUST WATCH"],
    "family": ["SO GOOD", "MUST WATCH", "UNDERRATED", "MAGICAL", "FREAKING GOOD"],
    "romance": ["SO GOOD", "HEARTBREAKING", "UNDERRATED", "MUST WATCH", "FREAKING GOOD"],
    "fantasy": ["EPIC", "INSANE", "FREAKING GOOD", "MAGICAL", "UNDERRATED"],
    "documentary": ["SHOCKING", "MIND BLOWING", "INSANE", "MUST WATCH", "UNBELIEVABLE"],
}
GENERIC = ["FREAKING GOOD", "INSANE", "MUST WATCH", "UNDERRATED", "MIND BLOWING", "SO GOOD"]
LAYOUTS = ("line", "band", "accent", "line", "accent")


def enabled() -> bool:
    return os.getenv("THUMBNAIL_TEXT", "").strip().lower() not in {"off", "false", "0", "no"}


# ---------------------------------------------------------------- words
def _clean(phrase: str) -> str:
    words = re.findall(r"[A-Za-z0-9'’-]+", str(phrase).upper().replace("’", "'"))
    return " ".join(words)


def _usable(phrase: str, max_words: int = 3) -> bool:
    words = phrase.split()
    return 1 <= len(words) <= max_words and len(phrase) <= 18 and all(len(w) <= 12 for w in words)


def title_number(title: str, count: int) -> str:
    found = re.search(r"\b([1-9]\d?)\b(?!\d)", re.sub(r"\b(?:19|20)\d{2}\b", "", title))
    return found.group(1) if found else str(max(1, count))


def title_subject(title: str) -> str:
    """The list's subject from the title, e.g. '5 Insane Prison Escape Movies' -> 'PRISON ESCAPE'."""
    words = [w for w in re.findall(r"[A-Za-z'’-]+", title)
             if w.casefold() not in STOP and w.casefold() not in HYPE]
    subject = " ".join(words[:3]).upper()
    return subject if subject and _usable(subject) else ""


def word_pool(title: str, phrases: list[str], genre: str) -> list[str]:
    """Short hooks, best first: the model's thumbnail phrases, hype words in the title, then the genre's bank."""
    pool = []
    for phrase in phrases or []:
        cleaned = _clean(phrase)
        kept = " ".join(w for w in cleaned.split() if w.casefold() not in {"top", "the", "of"})
        if not re.search(r"\d", kept) and _usable(kept):
            pool.append(kept)
    hype = [w.upper() for w in re.findall(r"[A-Za-z'-]+", title) if w.casefold() in HYPE]
    pool += hype
    pool += BANK.get(genre, []) + GENERIC
    seen, unique = set(), []
    for item in pool:
        if item and item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def text_plans(title: str, phrases: list[str], count: int, genre: str) -> list[dict]:
    """Five distinct text treatments: number, words, optional red-band tag, layout."""
    number = title_number(title, count)
    subject = title_subject(title)
    year = re.search(r"\b(?:19|20)\d{2}\b", title)
    tag = subject or (year.group(0) if year else genre.replace("scifi", "sci-fi").upper())
    pool = word_pool(title, phrases, genre)
    plans, used = [], set()
    for layout in LAYOUTS:
        options = [p for p in pool if p not in used]
        words = options[0] if options else "MUST WATCH"
        used.add(words)
        plans.append({"number": number, "words": words, "tag": tag if layout == "band" else "", "layout": layout})
    return plans


# ---------------------------------------------------------------- drawing
def _lines(words: str) -> list[str]:
    parts = words.split()
    if len(parts) <= 2:
        return parts
    return [" ".join(parts[:2]), " ".join(parts[2:])] if len(parts[0]) + len(parts[1]) <= 9 else [parts[0], " ".join(parts[1:])]


def _text(draw, xy, text, size, fill, anchor="lm"):
    draw.text(xy, text, font=brand_font("display", size), anchor=anchor, fill=fill,
              stroke_width=max(3, size // 16), stroke_fill=(0, 0, 0))


def _width(text: str, size: int) -> float:
    font = brand_font("display", size)
    return ImageDraw.Draw(Image.new("L", (1, 1))).textlength(text, font=font) + 2 * max(3, size // 16)


def render_block(plan: dict, unit: int) -> Image.Image:
    """The text block on a transparent background, cropped tight. ``unit`` is the word letter size."""
    pad = unit
    canvas = Image.new("RGBA", (WIDTH * 3, HEIGHT * 3), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    number, layout = plan["number"], plan["layout"]
    words = " ".join(_lines(plan["words"]))
    # One line on a shared baseline: number (yellow, larger), words, optional red tag.
    n_size = int(unit * 1.3)
    base = pad + n_size  # baseline
    _text(draw, (pad, base), number, n_size, YELLOW, "ls")
    x = pad + _width(number, n_size) + unit * 0.22
    parts = words.split()
    for i, word in enumerate(parts):
        last = i == len(parts) - 1
        fill = YELLOW if layout == "accent" and last and len(parts) > 1 else WHITE
        _text(draw, (x, base), word, unit, fill, "ls")
        x += _width(word, unit) + unit * 0.2
    tag = (plan.get("tag") or "") if layout == "band" else ""
    if tag:
        t_size = int(unit * 0.62)
        t_width = _width(tag, t_size) + unit * 0.4
        top = base - unit * 0.74
        draw.rectangle((x, top, x + t_width, base + unit * 0.02), fill=RED + (255,))
        draw.text((x + t_width / 2, (top + base) / 2), tag, font=brand_font("display", t_size), anchor="mm", fill=WHITE)
    box = canvas.getbbox()
    block = canvas.crop(box) if box else canvas.crop((0, 0, 1, 1))
    # soft drop shadow for depth
    shadow = Image.new("RGBA", (block.width + 24, block.height + 24), (0, 0, 0, 0))
    alpha = block.getchannel("A").point(lambda a: int(a * 0.7))
    shadow.paste(Image.new("RGBA", block.size, (0, 0, 0, 255)), (14, 14), alpha)
    shadow = shadow.filter(ImageFilter.GaussianBlur(6))
    shadow.alpha_composite(block, (4, 4))
    shadow.info["below"] = 20  # transparent shadow rows under the letters
    return shadow


# ---------------------------------------------------------------- placement
def _haar_faces(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Extra recall when YuNet is unavailable: frontal and both profile cascades on an equalised image."""
    from .thumbnail_studio import _detector
    gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    found = []
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml", "haarcascade_profileface.xml"):
        detector = _detector(name)
        if detector is None:
            continue
        found += [tuple(int(v) for v in box) for box in detector.detectMultiScale(gray, 1.08, 4, minSize=(28, 28))]
        if "profile" in name:
            width = gray.shape[1]
            found += [(width - x - w, y, w, h) for x, y, w, h in detector.detectMultiScale(cv2.flip(gray, 1), 1.08, 4, minSize=(28, 28))]
    return found


def face_zones(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """Face boxes on the finished thumbnail, padded to cover hair, chin and neck: (x0, y0, x1, y1)."""
    from .thumbnail_studio import _yunet, detect_faces
    scale = 640 / image.width
    small = image.convert("RGB").resize((640, round(image.height * scale)))
    bgr = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2BGR)
    boxes = detect_faces(bgr) if _yunet() is not None else _haar_faces(bgr)
    zones = []
    for x, y, w, h in boxes:
        x, y, w, h = (v / scale for v in (x, y, w, h))
        zones.append((int(x - 0.35 * w), int(y - 0.5 * h), int(x + 1.35 * w), int(y + 1.3 * h)))
    return zones


def _anchors(width: int, height: int, below: int = 20) -> list[tuple[str, int, int]]:
    """Bottom-edge spots: the letters sit EDGE pixels above the bottom of the picture."""
    W, H, m = WIDTH, HEIGHT, MARGIN
    y = H - EDGE - (height - below)
    return [("bottom", (W - width) // 2, y), ("bottom-left", m, y), ("bottom-right", W - m - width, y)]


MAX_SHARE = 0.92  # the line may run almost edge to edge


def _overlaps(box, zones) -> bool:
    x0, y0, x1, y1 = box
    return any(x0 < zx1 and zx0 < x1 and y0 < zy1 and zy0 < y1 for zx0, zy0, zx1, zy1 in zones)


def place(plan: dict, zones: list) -> tuple[Image.Image, int, int, str, int] | None:
    """The biggest text block that fits without touching a face, as (block, x, y, anchor, unit)."""
    for unit in [*range(MAX_UNIT, MIN_UNIT, -8), MIN_UNIT]:
        block = render_block(plan, unit)
        if block.width > WIDTH * MAX_SHARE:
            continue
        for name, x, y in _anchors(block.width, block.height, block.info.get("below", 20)):
            if not _overlaps((x, y, x + block.width, y + block.height), zones):
                return block, x, y, name, unit
    return None


def apply(image: Image.Image, plan: dict) -> tuple[Image.Image, dict | None]:
    """Draw the plan's text on ``image`` away from every face; (image, None) when no face-free spot fits."""
    zones = face_zones(image)
    found = place(plan, zones)
    if found is None:
        return image, None
    block, x, y, anchor, unit = found
    canvas = image.convert("RGBA")
    # A soft dark pool behind the letters keeps them readable on bright frames without boxing them in.
    glow = Image.new("L", canvas.size, 0)
    glow.paste(block.getchannel("A").point(lambda a: 255 if a else 0), (x, y))
    glow = glow.resize((WIDTH // 4, HEIGHT // 4)).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(9))
    glow = glow.resize(canvas.size).point(lambda a: int(a * 0.55))
    for zx0, zy0, zx1, zy1 in zones:  # never darken a face
        ImageDraw.Draw(glow).rectangle((zx0, zy0, zx1, zy1), fill=0)
    shade = Image.new("RGBA", canvas.size, (0, 0, 0, 255))
    shade.putalpha(glow)
    canvas = Image.alpha_composite(canvas, shade)
    canvas.alpha_composite(block, (x, y))
    return canvas.convert("RGB"), {"words": plan["words"], "number": plan["number"], "tag": plan.get("tag", ""),
                                   "layout": plan["layout"], "position": anchor, "letter_size": unit,
                                   "box": [x, y, x + block.width, y + block.height], "faces_avoided": len(zones)}
