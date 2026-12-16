"""Pick the thumbnail to upload: the most clickable of the ten finished designs, not always number one.

Each finished design gets a click score from:
- the picture itself (big readable face, sharpness, contrast, colour, exposure: studio.heuristic),
- what the vision model said about the frames inside it (action/spectacle, emotion intensity, genre fit),
- channel-style text on it (a hook reads better than a bare frame),
- and, when the local vision model is running, its own verdict on the FINISHED thumbnail:
  how much action/spectacle and shock/emotion it shows and how clickable it is.
Near-duplicates and typographic fallbacks are pushed down. The result is written to
thumbnail-choice.json, which the YouTube uploader reads; without it the uploader uses thumbnail-01.jpg.
"""
from __future__ import annotations

import time

from PIL import Image

VISION_SECONDS = 150   # total budget for rating finished designs
VISION_TOP = 6         # only the most promising designs are shown to the vision model


def _frame_signal(chosen) -> float:
    """0-1: the vision model's action/emotion notes and genre fit of the frames used in a design."""
    if not chosen:
        return 0.0
    values = []
    for candidate in chosen:
        notes = getattr(candidate, "notes", {}) or {}
        action, emotion = notes.get("action"), notes.get("emotion")
        rated = (action + emotion) / 20 if action is not None and emotion is not None else 0.35
        values.append(0.7 * rated + 0.3 * float(getattr(candidate, "genre_fit", 0.0) or 0.0))
    return sum(values) / len(values)


def local_score(image: Image.Image, entry: dict, chosen) -> float:
    from .thumbnail_studio import heuristic
    picture, _ = heuristic(image)                       # about 0-5
    score = picture + 3.0 * _frame_signal(chosen)
    if (entry.get("text") or {}).get("words"):
        score += 1.0
    if entry.get("near_duplicate_of"):
        score -= 1.5
    if entry.get("style") == "typographic-fallback":
        score -= 10.0
    return score


def vision_verdict(image: Image.Image, label: str, hint: str) -> float | None:
    """0-10 from the vision model for a finished design, or None when it is not available."""
    from . import scenes
    if not scenes.enabled():
        return None
    verdict = scenes.rate_thumbnail(image, label, hint)
    if verdict is None:
        return None
    # Our own countdown text is expected here, so the logo/text flag is ignored.
    return (verdict["action"] + verdict["emotion"] + verdict["score"]) / 3 + (0.5 if verdict["large_face"] else 0)


def choose(images: list[Image.Image], report: list[dict], chosen_per_design: list, profile: dict | None = None) -> dict:
    """Rank the finished designs; returns {"file", "ranking", "vision_rated"} and adds click_score to the report."""
    profile = profile or {"label": "", "hint": ""}
    scored = []
    for image, entry, chosen in zip(images, report, chosen_per_design):
        scored.append({"file": entry["file"], "local": round(local_score(image, entry, chosen), 3), "vision": None})
    order = sorted(range(len(scored)), key=lambda i: -scored[i]["local"])
    deadline, rated = time.monotonic() + VISION_SECONDS, 0
    for index in order[:VISION_TOP]:
        if report[index].get("style") == "typographic-fallback" or time.monotonic() >= deadline:
            continue
        verdict = vision_verdict(images[index], profile.get("label", ""), profile.get("hint", ""))
        if verdict is None:
            break
        scored[index]["vision"] = round(verdict, 2)
        rated += 1
    for item in scored:
        # Vision (0-10.5) counts as much as the local evidence when it is there.
        item["click_score"] = round(item["local"] + (0.6 * item["vision"] if item["vision"] is not None else 0), 3)
    if rated:  # designs the model never saw compete on equal terms with its average verdict
        mean = sum(i["vision"] for i in scored if i["vision"] is not None) / rated
        for item in scored:
            if item["vision"] is None:
                item["click_score"] = round(item["local"] + 0.6 * mean - 0.5, 3)
    for entry, item in zip(report, scored):
        entry["click_score"] = item["click_score"]
    ranking = sorted(scored, key=lambda i: (-i["click_score"], i["file"]))
    return {"file": ranking[0]["file"] if ranking else "thumbnail-01.jpg", "vision_rated": rated, "ranking": ranking}
