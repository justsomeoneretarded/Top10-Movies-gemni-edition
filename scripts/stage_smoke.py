"""Synthetic, model-free smoke test for cross-runner stage transport.

This does not evaluate narration quality, film identity or creative editing.
Production retains its normal source checks and real speech/AV verification.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import urllib.request
import wave

from movie_pipeline import production_stages as stages
from movie_pipeline.core import ffmpeg, duration, save_json, voice_reference, selected_narrator


def context():
    work = Path("work/jobs")/("b"*20)
    work.mkdir(parents=True, exist_ok=True)
    if os.getenv("CHECKPOINT_SCOPE"):
        save_json(Path("work/runner-diagnostics/current-job.json"), {
            "job_key": work.name, "scope": os.environ["CHECKPOINT_SCOPE"],
            "run_id": os.getenv("GITHUB_RUN_ID", ""), "commit": os.getenv("GITHUB_SHA", "")})
    return SimpleNamespace(work=work, films=[
        {"id": 1, "title": "Synthetic One", "year": 2025, "kind": "movie"},
        {"id": 2, "title": "Synthetic Two", "year": 2026, "kind": "movie"}],
        reference=voice_reference(selected_narrator(""), Path("assets/voices")))


def episode():
    return {"package": {"title": "Synthetic stage transport"}, "sections": [
        {"kind": "intro", "film": 0, "paragraphs": ["Synthetic opening."]},
        {"kind": "film", "film": 1, "paragraphs": ["Synthetic second review."]},
        {"kind": "film", "film": 0, "paragraphs": ["Synthetic first review."]},
        {"kind": "outro", "film": 0, "paragraphs": ["Synthetic ending."]}]}


def prepare(ctx):
    videos = []
    for i, color in enumerate(("blue", "red")):
        path = Path("work/footage")/f"synthetic-{i}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg("-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=30:d=3", "-an",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", path)
        save_json(path.with_suffix(".json"), {"source": "synthetic-fixture"})
        save_json(path.with_suffix(".gemini-video.json"), {"windows": [{"start": 0, "end": 3}]})
        videos.append(path)
    stages.save_prepared(ctx, {"pools": [[p] for p in videos], "trailers": videos,
        "original_primary_paths": videos, "original_primaries": set(map(str, videos)),
        "sources": [], "quality_report": {}, "width": 320, "height": 180,
        "shot_sets": [[{"start": 0, "end": 3}]]*2,
        "shot_lookup": {str(p): [{"start": 0, "end": 3}] for p in videos}})
    script = episode()
    for section in script["sections"]:
        stages.save_draft(ctx, stages.section_part(section), {"sections": [section]})
    assert stages.load_drafts(ctx) == script["sections"]
    stages.save_final(ctx, script)


def voice(ctx, part):
    script = stages.load_final(ctx)
    save_json(ctx.work/"script.json", script)
    contract = {"reference_sha256": stages.file_hash(ctx.reference), "backend": "local",
                "tts_model": "original", "route_files": {}}
    root = stages.ROOT/"voices"/part
    root.mkdir(parents=True, exist_ok=True)
    if part == "intro":
        stages.write_packet(root/"contract.json", contract)
    else:
        assert stages.restore_contract(ctx) == contract
    audio = ctx.work/"speech"/("f"*20+".wav")
    audio.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1); stream.setsampwidth(2); stream.setframerate(16000)
        stream.writeframes(b"\x20\x01"*16000)
    # A synthetic transport receipt, never a claim that this fixture was spoken.
    cues = [{"start": .1, "end": .9, "text": "Synthetic fixture"}]
    save_json(ctx.work/"speech-checks"/("f"*20+".verified.json"),
              {"audio_sha256": stages.file_hash(audio), "cues": cues})
    payload = {"part": part, "script_sha256": stages.script_sha(script),
               "voice_contract": stages.digest(contract), "synthetic_transport_fixture": True}
    if part == "cta":
        text = "Synthetic subscribe fixture."
        payload.update(plan={"text": text}, text_sha256=stages.digest(text),
                       verified=True, cues=cues, audio=stages.copy_audio(audio, root))
    else:
        section = next(s for s in script["sections"] if stages.section_part(s) == part)
        payload["paragraphs"] = [{"audio": stages.copy_audio(audio, root),
            "text_sha256": stages.digest(text), "verified": True, "delivery": "normal",
            "cues": cues} for text in section["paragraphs"]]
    stages.write_packet(root/"manifest.json", payload)
    print(f"Synthetic packet ready: {part}; holding briefly to exercise periodic checkpoint upload.", flush=True)
    time.sleep(12)


def check_retention():
    prefix = f"reliable-checkpoint-{os.environ['GITHUB_RUN_ID']}-fixture-voice-"
    url = (f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/"
           f"{os.environ['GITHUB_RUN_ID']}/artifacts?per_page=100")
    groups = {}
    for attempt in range(15):
        request = urllib.request.Request(url, headers={
            "Authorization": "Bearer "+os.environ["GITHUB_TOKEN"], "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.load(response)
        groups = {}
        for artifact in data["artifacts"]:
            name = artifact["name"]
            if name.startswith(prefix):
                scope = name.rsplit("-", 2)[0]
                groups.setdefault(scope, []).append(name)
        if len(groups) == 4 and all(len(names) == 2 for names in groups.values()):
            break
        time.sleep(1)
    assert len(groups) == 4 and all(len(names) == 2 for names in groups.values()), groups
    return {scope: len(names) for scope, names in groups.items()}


def render(ctx):
    from scripts.stage_voice_packets import install
    install(Path("completed-voices"))
    data = stages.load_prepared(ctx, media=True)
    script = stages.load_final(ctx)
    ready = stages.collect_speech(ctx, script)
    assert len(ready["speech"]) == 4 and len(ready["aligned"]) == 4
    assert len(data["media"]) == 2
    sample = Path("work/stage-smoke.mp4")
    ffmpeg("-i", data["trailers"][0], "-stream_loop", "-1", "-i", next(iter(ready["speech"].values())),
           "-map", "0:v:0", "-map", "1:a:0", "-t", 3, "-c:v", "libx264", "-c:a", "aac",
           "-pix_fmt", "yuv420p", sample)
    ffmpeg("-xerror", "-i", sample, "-f", "null", "-")
    assert 2.9 < duration(sample) < 3.2
    report = {"kind": "synthetic-cross-runner-transport", "paid_or_model_calls": 0,
              "source_hashes_verified": 2, "isolated_voice_parts": 5,
              "caption_clocks_verified": 4, "synthetic_av_decode": "passed",
              "per_parallel_worker_retention": check_retention(),
              "does_not_measure": ["voice quality", "film identity", "creative quality"]}
    save_json(Path("stage-smoke-report.json"), report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "voice", "render"))
    parser.add_argument("--part", default=os.getenv("PIPELINE_PART", "intro"))
    args = parser.parse_args()
    ctx = context()
    {"prepare": lambda: prepare(ctx), "voice": lambda: voice(ctx, args.part),
     "render": lambda: render(ctx)}[args.mode]()


if __name__ == "__main__":
    main()
