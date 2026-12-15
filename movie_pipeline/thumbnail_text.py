"""Bold channel-style text on half of the thumbnails, placed where it covers no face.

The look follows the channel's reference thumbnails: a huge yellow countdown number and one to three
punchy words ("5 FREAKING GOOD", "7 NON STOP FIGHT", "5 INSANE", "5 INSANE / PRISON ESCAPE" on a red band),
heavy black outline, soft shadow. Faces are found on the finished picture and the text block goes to the
largest clear spot (left, right, bottom, top or a corner); it shrinks before it would touch a face, and
when no clear spot is big enough the design is left text-free and the next design takes the text instead.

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
MIN_UNIT, MAX_UNIT = 56, 140   # word letter height range in pixels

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
LAYOUTS = ("stack", "band", "headline", "split", "stack")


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
        if layout == "headline":
            options = [p for p in options if len(p.split()) == 1] or options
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
    lines = _lines(plan["words"])
    if layout == "stack":
        # 5 | FREAKING / GOOD  -- number as tall as the stacked words
        n_size = int(unit * (1.02 * len(lines) + 0.12) / 0.86) if len(lines) > 1 else int(unit * 1.5)
        _text(draw, (pad, pad + n_size * 0.5), number, n_size, YELLOW)
        x = pad + _width(number, n_size) + unit * 0.12
        top = pad + n_size * 0.5 - (len(lines) - 1) * unit * 0.51
        for i, line in enumerate(lines):
            _text(draw, (x, top + i * unit * 1.02), line, unit, WHITE)
    elif layout == "split":
        # 7 on top, NON STOP / FIGHT centred below, last line yellow
        n_size = int(unit * 1.6)
        widths = [_width(line, unit) for line in lines] + [_width(number, n_size)]
        cx = pad + max(widths) / 2
        _text(draw, (cx, pad + n_size * 0.5), number, n_size, YELLOW, "mm")
        y = pad + n_size * 1.02 + unit * 0.5
        for i, line in enumerate(lines):
            fill = YELLOW if len(lines) > 1 and i == len(lines) - 1 else WHITE
            _text(draw, (cx, y + i * unit * 1.02), line, unit, fill, "mm")
    elif layout == "headline":
        # small white 5 above one huge yellow word
        big = int(unit * 1.45)
        n_size = int(unit * 1.05)
        text = " ".join(lines)
        cx = pad + max(_width(text, big), _width(number, n_size)) / 2
        _text(draw, (cx, pad + n_size * 0.5), number, n_size, WHITE, "mm")
        _text(draw, (cx, pad + n_size * 1.02 + big * 0.5), text, big, YELLOW, "mm")
    else:  # band: 5 INSANE / red band PRISON ESCAPE
        n_size = int(unit * 1.25)
        text = " ".join(lines)
        y = pad + n_size * 0.5
        _text(draw, (pad, y), number, n_size, YELLOW)
        x = pad + _width(number, n_size) + unit * 0.18
        _text(draw, (x, y + n_size * 0.04), text, unit, WHITE)
        row_width = x + _width(text, unit) - pad
        tag = plan.get("tag") or ""
        if tag:
            t_size = int(unit * 0.62)
            t_width = _width(tag, t_size) + unit * 0.5
            band_w = max(row_width, t_width)
            top = pad + n_size * 0.98
            draw.rectangle((pad, top, pad + band_w, top + t_size * 1.25), fill=RED + (255,))
            draw.text((pad + band_w / 2, top + t_size * 0.64), tag, font=brand_font("display", t_size),
                      anchor="mm", fill=WHITE)
    box = canvas.getbbox()
    block = canvas.crop(box) if box else canvas.crop((0, 0, 1, 1))
    # soft drop shadow for depth
    shadow = Image.new("RGBA", (block.width + 24, block.height + 24), (0, 0, 0, 0))
    alpha = block.getchannel("A").point(lambda a: int(a * 0.7))
    shadow.paste(Image.new("RGBA", block.size, (0, 0, 0, 255)), (14, 14), alpha)
    shadow = shadow.filter(ImageFilter.GaussianBlur(6))
    shadow.alpha_composite(block, (4, 4))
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
        zones.append((int(x - 0.4 * w), int(y - 0.5 * h), int(x + 1.4 * w), int(y + 1.8 * h)))
    return zones


def _anchors(width: int, height: int) -> list[tuple[str, int, int]]:
    W, H, m = WIDTH, HEIGHT, MARGIN
    mid_y, mid_x = (H - height) // 2, (W - width) // 2
    return [("left", m, mid_y), ("right", W - m - width, mid_y), ("bottom", mid_x, H - m - height),
            ("bottom-left", m, H - m - height), ("bottom-right", W - m - width, H - m - height),
            ("top-left", m, m), ("top-right", W - m - width, m), ("top", mid_x, m),
            ("left-low", m, int(H * 0.58 - height / 2)), ("right-low", W - m - width, int(H * 0.58 - height / 2)),
            ("center", mid_x, mid_y)]


PREFERENCE = {"stack": ("left", "right", "left-low", "right-low", "bottom-left", "bottom-right", "top-left", "top-right"),
              "band": ("bottom-left", "bottom-right", "left-low", "right-low", "left", "right", "bottom", "top-left"),
              "headline": ("bottom", "bottom-left", "bottom-right", "top", "left", "right", "center"),
              "split": ("center", "bottom", "left", "right", "top", "bottom-left", "bottom-right")}


MAX_SHARE = {"stack": 0.56, "band": 0.62, "headline": 0.62, "split": 0.5}


def _overlaps(box, zones) -> bool:
    x0, y0, x1, y1 = box
    return any(x0 < zx1 and zx0 < x1 and y0 < zy1 and zy0 < y1 for zx0, zy0, zx1, zy1 in zones)


def place(plan: dict, zones: list) -> tuple[Image.Image, int, int, str, int] | None:
    """The biggest text block that fits without touching a face, as (block, x, y, anchor, unit)."""
    order = PREFERENCE.get(plan["layout"], PREFERENCE["stack"])
    for unit in [*range(MAX_UNIT, MIN_UNIT, -8), MIN_UNIT]:
        block = render_block(plan, unit)
        # Like the reference thumbnails: bold but never more than about half the frame.
        if block.width > WIDTH * MAX_SHARE[plan["layout"]] or block.height > HEIGHT * 0.72:
            continue
        spots = {name: (x, y) for name, x, y in _anchors(block.width, block.height)}
        names = [*order, *(n for n in spots if n not in order)]
        for name in names:
            x, y = spots[name]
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
