"""Verified handoffs for separate preparation, writing, voice and render jobs.

Packets are specific to a workflow run, code revision, inputs and voice reference.
Large source videos are transferred once to the render job, never to writers or
voice workers. Model and Python caches are deliberately outside these handoffs.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil

from .core import PipelineError, save_json

ROOT = Path("work/stages")
VERSION = 1
MAX_JSON = 128 * 1024 * 1024
PART = re.compile(r"(?:intro|outro|cta|film-(?:0|[1-9][0-9]?))\Z")


def phased():
    return os.getenv("PRODUCTION_PHASE", "") in {"sources", "finalize", "voice", "render"}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def safe_file(path, *, required=True):
    path = Path(path)
    if path.is_absolute() or not path.parts or path.parts[0] != "work":
        raise PipelineError("Stage file must be inside work/")
    current = Path(".")
    for part in path.parts:
        if part in {"", ".", ".."} or "\\" in part or any(ord(c) < 32 for c in part):
            raise PipelineError("Unsafe stage path")
        current /= part
        if current.is_symlink():
            raise PipelineError("Symlink in stage handoff")
    if required and not path.is_file():
        raise PipelineError(f"Required completed stage file is missing: {path}")
    return path


def binding():
    from .core import selected_narrator, voice_reference
    from .voice import selected_tts_model
    reference = voice_reference(selected_narrator(os.getenv("VIDEO_BRIEF", "")),
                                Path(os.getenv("VOICE_DIR", "assets/voices")))
    names = ("VIDEO_TITLE", "VIDEO_BRIEF", "MOVIE_LIST", "VIDEO_TYPE", "NARRATOR",
             "NARRATION_SPEED", "VIDEO_MINUTES", "TRY_4K", "SCRIPT_MODEL",
             "REQUESTED_AI_BACKEND", "GEMINI_FREE_ONLY", "GEMINI_TEXT_MODEL", "GEMINI_VISION_MODEL",
             "GEMINI_TTS_MODEL", "GITHUB_RUN_ID", "GITHUB_SHA")
    selection = {name: os.getenv(name, "") for name in names}
    selection["tts_model"] = selected_tts_model()
    selection["reference_sha256"] = file_hash(reference)
    # Bind registered voice identities without exposing their enrollment IDs.
    for name in ("GEMINI_VOICE_WARGUY", "GEMINI_VOICE_KIT_LASER", "GEMINI_VOICE_FEMALE"):
        selection[name] = hashlib.sha256(os.getenv(name, "").encode()).hexdigest()
    return digest(selection)


def write_packet(path, payload):
    from scripts.checkpoint_snapshot import clean_json
    payload = clean_json(payload)
    envelope = {"version": VERSION, "binding": binding(), "payload": payload,
                "sha256": digest(payload)}
    save_json(safe_file(path, required=False), envelope)
    return envelope


def read_packet(path):
    path = safe_file(path)
    if path.stat().st_size > MAX_JSON:
        raise PipelineError("Oversized stage metadata")
    value = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(value, dict) or value.get("version") != VERSION
            or value.get("binding") != binding()
            or value.get("sha256") != digest(value.get("payload"))):
        raise PipelineError(f"Stage handoff does not match this run, code, inputs or reference: {path.name}")
    return value["payload"]


def valid_part(part, films=None, *, cta=False):
    if not PART.fullmatch(part) or (part == "cta" and not cta):
        raise PipelineError("Invalid stage part")
    if part.startswith("film-") and films is not None and int(part[5:]) >= len(films):
        raise PipelineError("Stage film index is outside the request")
    return part


def section_part(section):
    return f"film-{section['film']}" if section.get("kind") == "film" else str(section.get("kind", ""))


def expected_parts(films):
    return ["intro", *[f"film-{i}" for i in reversed(range(len(films)))], "outro"]


def remember_inherited():
    """Record primaries already supplied by the parallel primary-source jobs."""
    inherited = {}
    for path in sorted(Path("work/footage").glob("*.mp4")):
        safe_file(path)
        inherited[str(path)] = file_hash(path)
    save_json(ROOT / "inherited.json", inherited)
    return inherited


def _link(source, destination):
    source = safe_file(source)
    destination = safe_file(destination, required=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def save_prepared(ctx, values):
    """Save small analysis metadata and only media absent from primary artifacts."""
    from scripts.checkpoint_snapshot import clean_json
    inherited_path = ROOT / "inherited.json"
    inherited = json.loads(inherited_path.read_text()) if inherited_path.exists() else {}
    paths = list(dict.fromkeys(str(path) for pool in values["pools"] for path in pool))
    media = []
    sidecars = {}
    for filename in paths:
        path = safe_file(filename)
        sha = file_hash(path)
        row = {"path": str(path), "sha256": sha, "bytes": path.stat().st_size}
        row["inherited"] = inherited.get(str(path)) == sha
        if not row["inherited"]:
            asset = ROOT / "source-media" / (sha + path.suffix.lower())
            _link(path, asset)
            row["asset"] = str(asset)
        media.append(row)
        # Keep actual analysis/identity, not yt-dlp headers, cookies or URLs with credentials.
        for suffix in (".json", ".shots.json", ".scenes.json", ".dialogue.json", ".gemini-video.json"):
            source = path.with_suffix(suffix)
            if source.is_file():
                safe_file(source)
                if source.stat().st_size > 16 * 1024 * 1024:
                    raise PipelineError("Oversized source analysis")
                # Full description embeddings stay with the renderer. Writers
                # receive only the small, source-linked scene summaries in films.
                value = clean_json(json.loads(source.read_text()))
                encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
                content_sha = hashlib.sha256(encoded).hexdigest()
                artifact = ROOT / "source-analysis" / (content_sha + ".json")
                safe_file(artifact, required=False).parent.mkdir(parents=True, exist_ok=True)
                artifact.write_bytes(encoded)
                sidecars[str(source)] = {"artifact": str(artifact), "sha256": content_sha,
                                         "bytes": len(encoded)}
    reports = {}
    for report in ctx.work.glob("*.json"):
        if report.name not in {"input.json", "research.json", "script.json"}:
            if report.stat().st_size <= 16 * 1024 * 1024:
                reports[report.name] = clean_json(json.loads(safe_file(report).read_text()))
    data = {**values, "films": ctx.films, "job_key": ctx.work.name,
            "media": media, "sidecars": sidecars, "reports": reports}
    # pathlib and sets are deliberately converted before entering the JSON schema.
    data["pools"] = [[str(path) for path in pool] for pool in values["pools"]]
    for field in ("trailers", "original_primary_paths"):
        data[field] = [str(path) for path in values[field]]
    data["original_primaries"] = sorted(values["original_primaries"])
    write_packet(ROOT / "sources" / "prepared.json", data)
    # Required harmless indexes permit empty optional transfer artifacts.
    save_json(ROOT / "source-analysis" / "index.json", {"files": len(sidecars)})
    save_json(ROOT / "source-media" / "index.json", {"files": len([m for m in media if not m["inherited"]])})
    print(f"Prepared {len(media)} verified sources; "
          f"{sum(not m['inherited'] for m in media)} new or refreshed videos need transfer.", flush=True)


def load_prepared(ctx, *, media=False):
    data = read_packet(ROOT / "sources" / "prepared.json")
    if data.get("job_key") != ctx.work.name or len(data.get("films", [])) != len(ctx.films):
        raise PipelineError("Prepared sources belong to a different production")
    for original, prepared in zip(ctx.films, data["films"]):
        if any(original.get(k) != prepared.get(k) for k in ("id", "title", "year", "kind")):
            raise PipelineError("Prepared source title identity changed")
    ctx.films = data["films"]
    flattened = {str(path) for pool in data["pools"] for path in pool}
    if flattened != {row.get("path") for row in data.get("media", [])}:
        raise PipelineError("Source packet media coverage differs from its accepted pool")
    allowed_sidecars = set()
    for row in data["media"]:
        path = Path(row["path"])
        if (path.parent != Path("work/footage") or path.suffix.lower() not in {".mp4", ".mkv", ".webm"}
                or not re.fullmatch(r"[0-9a-f]{64}", row.get("sha256", ""))
                or not isinstance(row.get("bytes"), int) or not 0 < row["bytes"] <= 4 * 1024**3
                or not isinstance(row.get("inherited"), bool)):
            raise PipelineError("Invalid prepared media identity")
        if not row["inherited"] and row.get("asset") != str(ROOT / "source-media" / (row["sha256"] + path.suffix.lower())):
            raise PipelineError("Invalid prepared media transfer path")
        allowed_sidecars.update(str(path.with_suffix(suffix)) for suffix in
            (".json", ".shots.json", ".scenes.json", ".dialogue.json", ".gemini-video.json"))
    if not set(data.get("sidecars", {})).issubset(allowed_sidecars):
        raise PipelineError("Prepared analysis path is outside the accepted source pool")
    if media:
        for row in data["media"]:
            target = safe_file(row["path"], required=False)
            if not row["inherited"]:
                asset = safe_file(row["asset"])
                if file_hash(asset) != row["sha256"] or asset.stat().st_size != row["bytes"]:
                    raise PipelineError("Transferred source video failed its integrity check")
                target.parent.mkdir(parents=True, exist_ok=True)
                _link(asset, target)
            if (not target.is_file() or file_hash(target) != row["sha256"]
                    or target.stat().st_size != row["bytes"]):
                raise PipelineError("A verified source artifact is missing or changed; restore the sources stage")
        for filename, row in data["sidecars"].items():
            if (not re.fullmatch(r"[0-9a-f]{64}", row.get("sha256", ""))
                    or row.get("artifact") != str(ROOT / "source-analysis" / (row["sha256"] + ".json"))
                    or not isinstance(row.get("bytes"), int) or not 0 < row["bytes"] <= 16 * 1024 * 1024):
                raise PipelineError("Invalid source-analysis handoff")
            artifact = safe_file(row["artifact"])
            if artifact.stat().st_size != row["bytes"] or file_hash(artifact) != row["sha256"]:
                raise PipelineError("Source-analysis transfer failed its integrity check")
            save_json(safe_file(filename, required=False), json.loads(artifact.read_text()))
    for filename, value in data["reports"].items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.json", filename):
            raise PipelineError("Invalid prepared report name")
        save_json(safe_file(ctx.work / filename, required=False), value)
    result = dict(data)
    result["pools"] = [[Path(path) for path in pool] for pool in data["pools"]]
    for field in ("trailers", "original_primary_paths"):
        result[field] = [Path(path) for path in data[field]]
    result["original_primaries"] = set(data["original_primaries"])
    return result


def save_draft(ctx, part, script):
    valid_part(part, ctx.films)
    sections = script.get("sections", [])
    if len(sections) != 1 or section_part(sections[0]) != part or not sections[0].get("paragraphs"):
        raise PipelineError("A writer must finish exactly its requested section")
    write_packet(ROOT / "drafts" / (part + ".json"), {"job_key": ctx.work.name,
                 "section": sections[0], "sources_sha256": read_sources_digest()})


def read_sources_digest():
    value = read_packet(ROOT / "sources" / "prepared.json")
    return digest(value)


def load_drafts(ctx):
    result = []
    for part in expected_parts(ctx.films):
        data = read_packet(ROOT / "drafts" / (part + ".json"))
        if (data.get("job_key") != ctx.work.name
                or data.get("sources_sha256") != read_sources_digest()
                or section_part(data["section"]) != part
                or not data["section"].get("paragraphs")):
            raise PipelineError(f"Review draft is incomplete or stale: {part}")
        result.append(data["section"])
    return result


def save_final(ctx, script):
    actual = [section_part(s) for s in script.get("sections", [])]
    if actual != expected_parts(ctx.films) or not script.get("package", {}).get("title"):
        raise PipelineError("The finalized episode is incomplete")
    payload = {"job_key": ctx.work.name, "sources_sha256": read_sources_digest(), "script": script}
    write_packet(ROOT / "final" / "script.json", payload)
    save_json(ctx.work / "script.json", script)


def load_final(ctx):
    data = read_packet(ROOT / "final" / "script.json")
    if (data.get("job_key") != ctx.work.name or data.get("sources_sha256") != read_sources_digest()
            or [section_part(s) for s in data.get("script", {}).get("sections", [])] != expected_parts(ctx.films)):
        raise PipelineError("Final script handoff is incomplete or belongs to other source analyses")
    return deepcopy(data["script"])


def script_sha(script):
    return digest(script)


def copy_audio(path, target_root):
    path = safe_file(path)
    sha = file_hash(path)
    target = target_root / (sha + ".wav")
    if path != target:
        _link(path, target)
    return {"path": str(target), "sha256": sha, "bytes": target.stat().st_size}


def verify_audio(row):
    path = safe_file(row["path"])
    if file_hash(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
        raise PipelineError("Verified narration artifact has changed")
    return path


def collect_speech(ctx, script):
    """Require every verified paragraph; never silently generate missing work here."""
    speech, aligned, labels = {}, {}, Counter()
    contract = read_packet(ROOT / "voices" / "intro" / "contract.json")
    cta = None
    for part in [*expected_parts(ctx.films), "cta"]:
        data = read_packet(ROOT / "voices" / part / "manifest.json")
        if (data.get("script_sha256") != script_sha(script)
                or data.get("voice_contract") != digest(contract) or data.get("part") != part):
            raise PipelineError("Narration belongs to a different final script or speaker")
        if part == "cta":
            cta = data
            continue
        indices = [i for i, section in enumerate(script["sections"]) if section_part(section) == part]
        if len(indices) != 1:
            raise PipelineError("Invalid narration section identity")
        index = indices[0]
        section = script["sections"][index]
        if len(data["paragraphs"]) != len(section["paragraphs"]):
            raise PipelineError("Missing verified narration paragraph; retry its voice worker")
        for p, (row, text) in enumerate(zip(data["paragraphs"], section["paragraphs"])):
            if (row.get("text_sha256") != digest(text) or row.get("verified") is not True
                    or not isinstance(row.get("cues"), list) or not row["cues"]):
                raise PipelineError("Narration verification proof is missing or mismatched")
            path = verify_audio(row["audio"])
            from .core import duration
            measured = duration(path)
            cues = row["cues"]
            import math
            previous_end = 0.
            for cue in cues:
                start, end = float(cue["start"]), float(cue["end"])
                if not (math.isfinite(start) and math.isfinite(end) and
                        previous_end - .001 <= start < end <= measured + .12):
                    raise PipelineError("Transferred caption timing is invalid")
                previous_end = end
            if any(not 0 <= float(c["start"]) < float(c["end"]) <= measured + .12 for c in cues):
                raise PipelineError("Transferred caption times fall outside their narration")
            speech[(index, p)], aligned[(index, p)] = path, cues
            labels[row["delivery"]] += 1
    if not cta or not cta.get("verified") or not cta.get("cues"):
        raise PipelineError("Verified subscribe speech is missing")
    cta_audio = verify_audio(cta["audio"])
    if cta.get("text_sha256") != digest(cta["plan"]["text"]):
        raise PipelineError("Subscribe text differs from its verified speech")
    restore_contract(ctx, contract)
    return {"speech": speech, "aligned": aligned, "cta_audio": cta_audio,
            "cta_cues": cta["cues"], "cta_plan": cta["plan"], "cta_text": cta["plan"]["text"],
            "delivery_report": dict(labels), "contract": contract}


def restore_contract(ctx, contract=None):
    contract = contract or read_packet(ROOT / "voices" / "intro" / "contract.json")
    if contract.get("reference_sha256") != file_hash(ctx.reference):
        raise PipelineError("Voice reference changed between workers")
    for filename, state in contract.get("route_files", {}).items():
        if not re.fullmatch(r"voice-backend-[0-9a-f]{20}\.json", filename):
            raise PipelineError("Invalid voice route checkpoint")
        save_json(safe_file(ctx.work / "speech" / filename, required=False), state)
    return contract


def write_stage_report(output):
    reports = {}
    for folder in ("sources", "final", "drafts", "voices"):
        files = []
        for path in (ROOT / folder).rglob("*.json"):
            files.append(str(path.relative_to(ROOT)))
        reports[folder] = files
    outline_path = Path("work/runner-diagnostics/outline-result.json")
    try:
        outline = json.loads(outline_path.read_text())
    except (OSError, ValueError):
        outline = {"status": "receipt_unavailable"}
    save_json(output / "production-stages.json", {"version": VERSION, "optional_outline": outline,
              "binding": binding(), "completed": reports,
              "render_rebuilds_missing_script_or_speech": False})


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inherit", "check"))
    args = parser.parse_args()
    if args.mode == "inherit":
        remember_inherited()
    else:
        read_packet(ROOT / "sources" / "prepared.json")


if __name__ == "__main__":
    main()
