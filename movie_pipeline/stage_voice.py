"""Generate and verify one finalized section, with a shared episode voice contract."""
from __future__ import annotations
from collections import Counter
import json
import os
from pathlib import Path

from .core import PipelineError, duration, ffmpeg, save_json
from . import production_stages as stages


def _factory(reference, cache):
    # Gemini edition supplies its existing registered-voice guard. Other
    # editions keep the original local narrator object and selected model.
    from . import cli
    if hasattr(cli, "episode_narrator"):
        return cli.episode_narrator(reference, cache)
    from .voice import Narrator
    return Narrator(reference, cache)


def _contract(ctx):
    from .voice import selected_tts_model
    files = {}
    selected_path = ctx.work / "speech" / ("voice-backend-" + stages.file_hash(ctx.reference)[:20] + ".json")
    for path in ([selected_path] if selected_path.exists() else []):
        stages.safe_file(path)
        files[path.name] = json.loads(path.read_text())
    from . import cli
    if not files and hasattr(cli, "episode_narrator"):
        # Lock a local fallback even if Gemini access recovers on a later worker.
        reference_hash = stages.file_hash(ctx.reference)
        state = {"version": 1, "reference_sha256": reference_hash,
                 "backend": "local", "started": True, "reason": "finalized_intro_route"}
        filename = f"voice-backend-{reference_hash[:20]}.json"
        save_json(ctx.work / "speech" / filename, state)
        files[filename] = state
    backend = next((state.get("backend") for state in files.values()), "local")
    if backend not in {"local", "gemini"}:
        raise PipelineError("Narration route was not established")
    if backend == "gemini" and any(not state.get("started") for state in files.values()):
        raise PipelineError("Registered narration route has not generated a take")
    return {"reference_sha256": stages.file_hash(ctx.reference),
            "tts_model": selected_tts_model(), "backend": backend, "route_files": files}


def _check_contract(ctx, expected):
    actual = _contract(ctx)
    if (actual["reference_sha256"] != expected["reference_sha256"]
            or actual["tts_model"] != expected["tts_model"]
            or actual["backend"] != expected["backend"]):
        raise PipelineError("A voice worker attempted to change the episode speaker or model")
    for name, before in expected.get("route_files", {}).items():
        after = actual["route_files"].get(name, {})
        for key in ("backend", "model", "voice_hash", "reference_sha256"):
            if before.get(key) != after.get(key):
                raise PipelineError("Registered voice identity changed between sections")
    return actual


def run(ctx, script, part, title, brief, movies):
    """Speech checks and same-voice recovery run here, before handing off audio."""
    from faster_whisper import WhisperModel
    from .speech_recovery import SpeechRecovery, SpeechRecoveryError
    from .script import aligned_delivery
    from .soundtrack import theme_for, narration_rate
    from .sound_design import delivery_speed, narration_speed
    from .voice import paced_take
    from .cta import cta_variants, prepare_cta

    stages.valid_part(part, ctx.films, cta=True)
    root = stages.ROOT / "voices" / part
    expected = None if part == "intro" else stages.restore_contract(ctx)
    recognizer = WhisperModel("base.en", device="cpu", compute_type="int8",
                             cpu_threads=min(os.cpu_count() or 2, 4))
    recovery = SpeechRecovery(recognizer, lambda: _factory(ctx.reference, ctx.work / "speech"),
        ctx.work / "speech-checks", fallback_factory=lambda: WhisperModel(
            "small.en", device="cpu", compute_type="int8", cpu_threads=min(os.cpu_count() or 2, 4),
            download_root=os.getenv("SPEECH_VERIFY_MODEL_DIR") or None))
    theme = theme_for(title, brief)
    voice_rate = narration_rate(theme)
    paragraphs = []
    report = Counter()
    result = {"part": part, "script_sha256": stages.script_sha(script),
              "theme": theme, "narration_rate": voice_rate}
    try:
        if part == "cta":
            suggestion = script.get("package", {}).get("subscribe")
            plan = (prepare_cta(title, brief, title+brief+movies, ctx.work / "memes", suggestion=suggestion)
                    if suggestion else prepare_cta(title, brief, title+brief+movies, ctx.work / "memes"))
            last_error = None
            for candidate in cta_variants(plan):
                try:
                    audio, cues = recovery.recover(candidate["text"], label="subscribe break",
                                                   max_seconds=8, allow_split=False)
                    plan = candidate
                    break
                except SpeechRecoveryError as exc:
                    last_error = exc
            else:
                raise SpeechRecoveryError(f"No complete short subscribe take could be verified. {last_error}")
            speed = round(delivery_speed(voice_rate, "normal", words=len(plan["text"].split()),
                                        seconds=duration(audio)) * narration_speed(), 3)
            paced = paced_take(audio, speed) if speed != 1 else audio
            result.update(plan=plan, audio=stages.copy_audio(paced, root),
                          cues=[{**cue, "start": cue["start"]/speed, "end": cue["end"]/speed}
                                for cue in cues],
                          text_sha256=stages.digest(plan["text"]), verified=True)
            # Reaction media paths are intentionally not transferred. The render
            # step resolves the same verified joke/gesture using the existing CTA logic.
            for key, value in list(result["plan"].items()):
                if isinstance(value, Path):
                    result["plan"][key] = str(value)
        else:
            selected = [(i, section) for i, section in enumerate(script["sections"])
                        if stages.section_part(section) == part]
            if len(selected) != 1:
                raise PipelineError("The finalized script lacks this voice section")
            index, section = selected[0]
            labels = aligned_delivery(section)
            initial_takes = []
            speaker = _factory(ctx.reference, ctx.work / "speech")
            try:
                for p, text in enumerate(section["paragraphs"]):
                    print(f"Narrating finalized {part}, paragraph {p+1}", flush=True)
                    try:
                        initial_takes.append(speaker.speak(text, delivery=labels[p]))
                    except (RuntimeError, OSError, ValueError):
                        initial_takes.append(None)
            finally:
                # Do not load recovery's TTS alongside the initial generator.
                speaker.close()
            for p, (text, initial) in enumerate(zip(section["paragraphs"], initial_takes)):
                audio, cues = recovery.recover(text, initial,
                    label=f"{section['kind']} section {index+1}, paragraph {p+1}")
                speed = round(delivery_speed(voice_rate, labels[p], words=len(text.split()),
                                            seconds=duration(audio)) * narration_speed(), 3)
                paced = paced_take(audio, speed)
                row = {"audio": stages.copy_audio(paced, root),
                       "cues": [{**cue, "start": cue["start"]/speed, "end": cue["end"]/speed}
                                for cue in cues],
                       "text_sha256": stages.digest(text), "verified": True,
                       "delivery": labels[p], "speed": speed}
                paragraphs.append(row)
                report[labels[p]] += 1
                if p == 0:
                    # Preserve matched dry/processed/paced excerpts from the
                    # exact selected narrator instead of relying on ASR alone.
                    for name, source in (("before-pacing", audio), ("after-pacing", paced),
                                         ("dry", audio.with_suffix(".dry.wav"))):
                        if source.is_file():
                            destination = root / ("voice-" + name + ".wav")
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            ffmpeg("-i", source, "-t", 12, "-c:a", "pcm_s24le", destination)
            result["paragraphs"] = paragraphs
            result["delivery"] = dict(report)
    finally:
        recovery.close()
    if part == "intro":
        contract = _contract(ctx)
        stages.write_packet(root / "contract.json", contract)
        output = os.getenv("GITHUB_OUTPUT")
        if output:
            with open(output, "a", encoding="utf-8") as stream:
                stream.write(f"voice_parallel={1 if contract['backend'] == 'gemini' else 4}\n")
    else:
        _check_contract(ctx, expected)
        contract = expected
    result["voice_contract"] = stages.digest(contract)
    stages.write_packet(root / "manifest.json", result)
    print(f"Completed verified narration for {part}; script and speaker remain fixed.", flush=True)
    return result
