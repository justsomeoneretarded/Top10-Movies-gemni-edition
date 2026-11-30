"""Exercise fixes against existing production evidence; never generate a video or call a model."""
from __future__ import annotations
import base64
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import zipfile
from PIL import Image, ImageDraw, ImageFont
from types import SimpleNamespace

from movie_pipeline import shots
from movie_pipeline.story_review import concise_intro
from movie_pipeline.voice import speech_check
from movie_pipeline.window_review import clean_window
from movie_pipeline.thumbnail_studio import Candidate, _alternative_design, GENRE_PROFILES, face_quality

ROOT = Path("evidence-input").resolve()
OUT = Path("evidence-output")
OUT.mkdir(exist_ok=True)


def unpack():
    # Some historical packages contain an inner ZIP. Never extract paths supplied
    # by an artifact outside our dedicated inspection folder.
    for archive in list(ROOT.rglob("*.zip"))[:4]:
        with zipfile.ZipFile(archive) as stream:
            entries = stream.infolist()
            if len(entries) > 1800 or sum(i.file_size for i in entries) > 1_000_000_000:
                raise ValueError("Unexpected historical package")
            dest = ROOT / "unpacked" / archive.stem
            for item in entries:
                target = (dest/item.filename).resolve()
                if not target.is_relative_to(ROOT) or ((item.external_attr >> 16) & 0o170000) == 0o120000:
                    raise ValueError("Unsafe artifact member")
                if item.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with stream.open(item) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)


def emit_image(path):
    print("QUALITY_EVIDENCE_IMAGE " + json.dumps({
        "file": path.name, "mime": "image/jpeg",
        "base64": base64.b64encode(path.read_bytes()).decode()}), flush=True)


unpack()
report = {"scope": "historical exported samples, no new production or model calls",
          "rank_checks": [], "intro": {}, "window_review": {}, "thumbnail_crop_exercises": []}
# Confirm exactly the current failed job, not an older cached episode.
wanted_hash = os.getenv("EVIDENCE_JOB_HASH", "")
if wanted_hash:
    candidates = [p for p in ROOT.rglob("speech-verification.json") if wanted_hash in str(p)]
    if not candidates:
        raise RuntimeError("Current failed-job transcript evidence missing")
    checks = json.loads(candidates[0].read_text()).get("checks", [])
    for check in checks:
        expected, heard = check.get("expected", ""), check.get("heard", "")
        if not expected or not heard or "paragraph 1" not in check.get("label", ""):
            continue
        if not expected.startswith("Number 1:"):
            continue
        verdict = speech_check(expected, [{"start": 0, "end": check.get("seconds", 3), "text": heard}])
        report["rank_checks"].append({"expected": expected, "heard": heard,
                                     "previously_accepted": check.get("accepted", False),
                                     "now_accepted": verdict["accepted"], "reason": verdict["reason"]})
    if not any(c["now_accepted"] and not c["previously_accepted"] for c in report["rank_checks"]):
        raise RuntimeError("Observed rank formatting failure did not recover")
    if any(c["now_accepted"] for c in report["rank_checks"] if "Rachel" in c["heard"]):
        raise RuntimeError("Wrong recognized title was accepted")

videos = list(ROOT.rglob("final-video.mp4"))
if not videos:
    raise RuntimeError("Historical final export unavailable")
video = videos[0]
small = OUT/"opening-sample.mp4"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-t", "50",
                "-vf", "scale=960:-2", "-an", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "20", str(small)], check=True, timeout=120)
if not shutil.which("tesseract"):
    raise RuntimeError("Actual interval OCR check requires Tesseract")
selector = SimpleNamespace(titles={})
for start in (2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 32.5, 37.5, 42.5):
    clean_window(selector, video, start, 5)
# Compare point extraction on original bytes and the re-encoded inspection copy.
# These are diagnostics only; production checks now use the renderer's FFmpeg seek.
from movie_pipeline.window_review import decode_window
comparisons = []
comparison_sheet = Image.new("RGB", (960, 225), "#111217")
comparison_draw = ImageDraw.Draw(comparison_sheet)
for index, (name, source, renderer) in enumerate((
        ("source / FFmpeg", video, True), ("inspection copy / FFmpeg", small, True),
        ("inspection copy / OpenCV", small, False))):
    picture = (next(decode_window(source, 12, .1, still=True))[1] if renderer
               else shots.get_frame(source, 12))
    picture = picture.convert("RGB")
    comparisons.append({"reader": name, "at": 12,
                        "ocr": shots.frame_text(picture.crop((0, round(picture.height*.12),
                                                            picture.width, round(picture.height*.83))))})
    picture.thumbnail((320, 180))
    comparison_sheet.paste(picture, (index*320, 20))
    comparison_draw.text((index*320+4, 4), name, fill="white")
comparison_path = OUT/"decoder-comparison.jpg"
comparison_sheet.save(comparison_path, quality=88)
emit_image(comparison_path)
report["decoder_comparison"] = comparisons
# Focused OCR diagnostics: exact historical frames, no production or model calls.
from movie_pipeline.window_review import scene_text, text_slate
from PIL import ImageOps
import numpy as np
focus = []
focus_sheet = Image.new("RGB", (960, 3*210), "#111217")
focus_draw = ImageDraw.Draw(focus_sheet)
for i, at in enumerate((11.6, 11.8, 12.0, 12.2, 12.4, 12.6)):
    full = next(decode_window(video, at, .1, still=True))[1]
    picture = full.crop((0, round(full.height*.12), full.width, round(full.height*.83)))
    gray = np.asarray(picture.convert("L").resize((320, 176)), dtype=np.float32)
    tiles = gray.reshape(11,16,20,16).transpose(0,2,1,3).reshape(-1,256)
    txt = scene_text(picture)
    row = {"at":at, "flat":float(np.mean(tiles.std(axis=1)<10)),
           "contrast":float(np.percentile(gray,98)-np.percentile(gray,50)),
           "scene_text":txt,"slate":text_slate(picture,txt),"variants":[]}
    if at == 12:
        import io
        for tag, variant, psm in (
            ("full11",picture,11),
            ("inverted11",ImageOps.invert(ImageOps.autocontrast(picture.convert("L"))),11),
            ("line7",full.crop((0, round(full.height*.28), full.width, round(full.height*.52))),7),
            ("line6",full.crop((0, round(full.height*.28), full.width, round(full.height*.52))),6)):
            buf=io.BytesIO()
            ImageOps.invert(ImageOps.autocontrast(variant.convert("L"))).save(buf,format="PNG")
            proc=subprocess.run(["tesseract","stdin","stdout","--psm",str(psm)],
                input=buf.getvalue(),capture_output=True,timeout=3)
            row["variants"].append({"variant":tag,"text":proc.stdout.decode(errors="ignore")})
    thumb=full.copy()
    thumb.thumbnail((475,180))
    focus_sheet.paste(thumb,((i%2)*480,(i//2)*210+20))
    focus_draw.text(((i%2)*480+5,(i//2)*210+3),str(at)+"s",fill="white")
    focus.append(row)
focus_path=OUT/"exact-card-diagnostics.jpg"
focus_sheet.save(focus_path,quality=87)
emit_image(focus_path)
print("FOCUSED_OCR_REPORT "+json.dumps(focus),flush=True)


report["window_review"] = selector.window_review
report["ocr_samples"] = [{"at": stamp[1], "text": value["text"]} for stamp, value in getattr(selector, "_window_ocr", {}).items() if isinstance(value, dict) and value.get("text")]
# Successful OCR of a known prior mistake demonstrates real-media coverage.
# A particular old export can lack a credit at our sampled point; report that
# honestly rather than fabricating a newly rendered result.
found = selector.window_review["rejected_windows"]
print("QUALITY_WINDOW_REJECTIONS " + json.dumps(found), flush=True)
sheet = Image.new("RGB", (960, max(1, len(found))*205), "#111217")
draw = ImageDraw.Draw(sheet)
for i, row in enumerate(found):
    frame = next(decode_window(video, row["at"], .1, still=True))[1]
    frame.thumbnail((355, 190))
    sheet.paste(frame, (0, i*205))
    draw.text((365, i*205+15), f'{row["at"]:.2f}s: {row["kind"]}', fill="white")
    draw.text((365, i*205+40), row["text"][:85].replace("\n", " "), fill="white")
if found:
    path = OUT/"rejected-promo-examples.jpg"
    sheet.save(path, quality=85)
    emit_image(path)

scripts = list(ROOT.rglob("final-script.txt"))
if scripts:
    previous = scripts[0].read_text().split("Number ", 1)[0].strip()
    compact = concise_intro([p for p in previous.split("\n\n") if p.strip()])
    report["intro"] = {"before": previous, "after": compact,
                       "before_words": len(previous.split()),
                       "after_words": len(" ".join(compact).split())}

# Use actual old source thumbnails only to exercise the new focal crop path.
# This is explicitly a crop exercise, not a regenerated thumbnail quality claim.
photos = [p for p in sorted(ROOT.rglob("thumbnail-*.jpg")) if p.name in {
    "thumbnail-03.jpg", "thumbnail-05.jpg", "thumbnail-06.jpg"}][:3]
sheet = Image.new("RGB", (960, max(1, len(photos))*295), "#111217")
draw = ImageDraw.Draw(sheet)
for i, path in enumerate(photos):
    photo = Image.open(path).convert("RGB")
    candidate = Candidate(photo, i, "historical-export-crop-exercise", score=5)
    face, quality, good = face_quality(photo)
    candidate.face = face
    candidate.notes = {"good_face": good, "face_quality": quality}
    after, _, receipt = _alternative_design(
        [candidate], [], [], i+3, GENRE_PROFILES["scifi"], "scifi")
    for col, picture in enumerate((photo, after)):
        picture = picture.copy()
        picture.thumbnail((475, 267))
        sheet.paste(picture, (col*480, i*295+24))
        draw.text((col*480+5, i*295+5),
                  path.name + (" before" if col == 0 else " focal-crop exercise"), fill="white")
    report["thumbnail_crop_exercises"].append({"file": path.name, "receipt": receipt})
if photos:
    path = OUT/"crop-exercises.jpg"
    sheet.save(path, quality=87)
    emit_image(path)
(OUT/"evidence-report.json").write_text(json.dumps(report, indent=2))
print("QUALITY_EVIDENCE_REPORT " + json.dumps(report), flush=True)
