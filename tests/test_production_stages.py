import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import wave

import pytest
import yaml

from movie_pipeline.core import PipelineError
from movie_pipeline import production_stages as stages


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stages, "binding", lambda: "same-run-code-input-and-reference")
    work = Path("work/jobs/" + "a"*20)
    work.mkdir(parents=True)
    reference = Path("work/reference.ogg")
    reference.write_bytes(b"the selected reference")
    films = [{"id": 1, "title": "One", "year": 2025, "kind": "movie"},
             {"id": 2, "title": "Two", "year": 2026, "kind": "movie"}]
    return SimpleNamespace(work=work, reference=reference, films=films)


def prepared(ctx, *, inherited=False):
    source = Path("work/footage/one.mp4")
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"original verified source bytes")
    source.with_suffix(".json").write_text(json.dumps({"source": "https://youtube.com/watch?v=abc"}))
    source.with_suffix(".gemini-video.json").write_text(json.dumps({"windows": [{"start": 0, "end": 2}]}))
    if inherited:
        stages.remember_inherited()
    values = {"pools": [[source], [source]], "trailers": [source, source],
              "original_primary_paths": [source, source], "original_primaries": {str(source)},
              "shot_sets": [[{"start": 0, "end": 3}]]*2,
              "shot_lookup": {str(source): [{"start": 0, "end": 3}]},
              "width": 1920, "height": 1080, "quality_report": {}, "sources": [],
              "scene_maps": {}, "gemini_report": {"titles": [], "sources_total": 1, "sources_mapped": 0}}
    stages.save_prepared(ctx, values)
    return source


def script_for(ctx):
    return {"package": {"title": "Two recommendations"}, "sections": [
        {"kind": "intro", "film": 0, "paragraphs": ["Two people face impossible choices."]},
        {"kind": "film", "film": 1, "paragraphs": ["Number two: Two.", "A driver finds a stolen suitcase."]},
        {"kind": "film", "film": 0, "paragraphs": ["Number one: One.", "A nurse hides a stranger from the police."]},
        {"kind": "outro", "film": 0, "paragraphs": ["Like and subscribe for more recommendations."]}]}


def write_wav(path, seconds=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x10\x01" * round(16000*seconds))


def speech_packets(ctx, script):
    audio = Path("work/speech/input.wav")
    write_wav(audio)
    contract = {"reference_sha256": stages.file_hash(ctx.reference), "backend": "local",
                "tts_model": "original", "route_files": {}}
    stages.write_packet(stages.ROOT/"voices/intro/contract.json", contract)
    for section in script["sections"]:
        part = stages.section_part(section)
        root = stages.ROOT/"voices"/part
        rows = [{"audio": stages.copy_audio(audio, root),
                 "text_sha256": stages.digest(text), "verified": True, "delivery": "normal",
                 "cues": [{"start": .1, "end": .9, "text": text}]}
                for text in section["paragraphs"]]
        stages.write_packet(root/"manifest.json", {
            "part": part, "script_sha256": stages.script_sha(script),
            "voice_contract": stages.digest(contract), "paragraphs": rows})
    part = "cta"
    stages.write_packet(stages.ROOT/"voices"/part/"manifest.json", {
        "part": part, "script_sha256": stages.script_sha(script), "voice_contract": stages.digest(contract),
        "plan": {"text": "Like and subscribe."}, "text_sha256": stages.digest("Like and subscribe."),
        "audio": stages.copy_audio(audio, stages.ROOT/"voices"/part), "verified": True,
        "cues": [{"start": .1, "end": .9, "text": "Like and subscribe."}]})
    return contract


def test_primary_media_is_not_duplicated_and_analysis_survives(environment):
    source = prepared(environment, inherited=True)
    data = stages.read_packet(stages.ROOT/"sources/prepared.json")
    assert data["media"][0]["inherited"] is True
    assert "asset" not in data["media"][0]
    assert str(source.with_suffix(".gemini-video.json")) in data["sidecars"]
    stages.load_prepared(environment, media=True)
    assert json.loads(source.with_suffix(".gemini-video.json").read_text())["windows"]


def test_writer_can_use_full_source_context_without_downloaded_videos(environment):
    source = prepared(environment)
    source.unlink()
    restored = stages.load_prepared(environment)
    assert restored["pools"][0] == [source]
    assert not source.exists()


def test_changed_primary_cannot_pass_source_handoff(environment):
    source = prepared(environment, inherited=True)
    source.write_bytes(b"another title")
    with pytest.raises(PipelineError, match="missing or changed"):
        stages.load_prepared(environment, media=True)


def test_refreshed_or_missing_primary_is_transferred_exactly(environment):
    source = prepared(environment)
    data = stages.read_packet(stages.ROOT/"sources/prepared.json")
    assert data["media"][0]["inherited"] is False
    original = source.read_bytes()
    source.unlink()
    stages.load_prepared(environment, media=True)
    assert source.read_bytes() == original


def test_corrupt_media_and_arbitrary_sidecar_paths_are_rejected(environment):
    prepared(environment)
    path = stages.ROOT/"sources/prepared.json"
    data = stages.read_packet(path)
    Path(data["media"][0]["asset"]).write_bytes(b"damaged")
    with pytest.raises(PipelineError, match="integrity"):
        stages.load_prepared(environment, media=True)
    data["sidecars"]["work/models/overwrite.json"] = {}
    stages.write_packet(path, data)
    with pytest.raises(PipelineError, match="outside"):
        stages.load_prepared(environment)


def test_packet_is_bound_to_run_revision_inputs_and_reference(environment, monkeypatch):
    path = stages.ROOT/"final/test.json"
    stages.write_packet(path, {"complete": True})
    monkeypatch.setattr(stages, "binding", lambda: "different-revision")
    with pytest.raises(PipelineError, match="does not match"):
        stages.read_packet(path)


def test_packet_edit_is_detected_even_with_same_run(environment):
    path = stages.ROOT/"final/test.json"
    stages.write_packet(path, {"complete": True})
    value = json.loads(path.read_text())
    value["payload"]["complete"] = False
    path.write_text(json.dumps(value))
    with pytest.raises(PipelineError, match="does not match"):
        stages.read_packet(path)


def test_symlink_handoffs_cannot_overwrite_models(environment):
    outside = Path("models")
    outside.mkdir()
    (stages.ROOT/"escape").parent.mkdir(parents=True, exist_ok=True)
    (stages.ROOT/"escape").symlink_to(outside.resolve(), target_is_directory=True)
    with pytest.raises(PipelineError, match="Symlink"):
        stages.write_packet(stages.ROOT/"escape/settings.json", {"bad": True})


def test_all_review_drafts_are_required_and_ordered(environment):
    prepared(environment)
    script = script_for(environment)
    for section in reversed(script["sections"]):
        stages.save_draft(environment, stages.section_part(section), {"sections": [section]})
    assert stages.load_drafts(environment) == script["sections"]
    (stages.ROOT/"drafts/film-0.json").unlink()
    with pytest.raises(PipelineError, match="missing"):
        stages.load_drafts(environment)


def test_draft_cannot_claim_a_different_movie_or_old_source_context(environment):
    prepared(environment)
    section = script_for(environment)["sections"][1]
    with pytest.raises(PipelineError, match="exactly"):
        stages.save_draft(environment, "film-0", {"sections": [section]})
    stages.save_draft(environment, "film-1", {"sections": [section]})
    data = stages.read_packet(stages.ROOT/"drafts/film-1.json")
    assert data["sources_sha256"] == stages.read_sources_digest()


def test_final_script_freezes_exact_sections(environment):
    prepared(environment)
    script = script_for(environment)
    stages.save_final(environment, script)
    assert stages.load_final(environment) == script
    incomplete = copy.deepcopy(script)
    incomplete["sections"].pop()
    with pytest.raises(PipelineError, match="incomplete"):
        stages.save_final(environment, incomplete)


def test_render_collects_verified_speech_and_measured_caption_clock(environment):
    script = script_for(environment)
    speech_packets(environment, script)
    ready = stages.collect_speech(environment, script)
    assert len(ready["speech"]) == 6
    assert ready["aligned"][(1, 1)][0]["text"] == script["sections"][1]["paragraphs"][1]
    assert ready["contract"]["backend"] == "local"
    assert ready["cta_text"] == "Like and subscribe."


@pytest.mark.parametrize("defect", ["missing", "changed-script", "wrong-speaker", "bad-clock", "unverified", "corrupt-audio"])
def test_render_rejects_missing_stale_or_damaged_voice_without_rebuilding(environment, monkeypatch, defect):
    from movie_pipeline import voice
    monkeypatch.setattr(voice, "Narrator", lambda *a, **k: pytest.fail("Render must not rebuild narration"))
    script = script_for(environment)
    speech_packets(environment, script)
    marker = stages.ROOT/"voices/film-0/manifest.json"
    value = stages.read_packet(marker)
    if defect == "missing":
        marker.unlink()
    elif defect == "changed-script":
        script["sections"][2]["paragraphs"][1] = "Different unrecorded speech."
    elif defect == "wrong-speaker":
        value["voice_contract"] = "different-model-or-reference"
        stages.write_packet(marker, value)
    elif defect == "bad-clock":
        value["paragraphs"][0]["cues"][0]["end"] = 4
        stages.write_packet(marker, value)
    elif defect == "unverified":
        value["paragraphs"][0]["verified"] = False
        stages.write_packet(marker, value)
    else:
        Path(value["paragraphs"][0]["audio"]["path"]).write_bytes(b"damaged audio")
    with pytest.raises((PipelineError, FileNotFoundError)):
        stages.collect_speech(environment, script)


def test_separate_artifacts_keep_identical_audio_names_isolated(environment):
    from scripts.stage_voice_packets import install
    script = script_for(environment)
    speech_packets(environment, script)
    import shutil
    root = Path("completed-voices")
    for part in [*stages.expected_parts(environment.films), "cta"]:
        shutil.copytree(stages.ROOT/"voices"/part, root/("stage-voice-"+part))
    shutil.rmtree(stages.ROOT/"voices")
    found = install(root)
    assert found == {"intro", "outro", "cta", "film-0", "film-1"}
    assert len(stages.collect_speech(environment, script)["speech"]) == 6


def test_optional_plan_failure_cannot_restart_the_whole_plan(tmp_path, monkeypatch):
    from movie_pipeline.script import Writer
    monkeypatch.setenv("EPISODE_PLAN_CACHE_ONLY", "true")
    writer = Writer(tmp_path)
    monkeypatch.setattr(writer, "ask", lambda *a, **k: pytest.fail("Must not repeat the planner"))
    assert writer.plan("Two recommendations", "Stories", [{"title": "One", "year": 2025}]) == {}


def test_final_assembly_does_not_regenerate_completed_reviews(tmp_path, monkeypatch):
    from movie_pipeline.script import Writer
    writer = Writer(tmp_path)
    films = [{"title": "One", "year": 2025}, {"title": "Two", "year": 2026}]
    script = script_for(SimpleNamespace(films=films))
    monkeypatch.setattr(writer, "plan", lambda *a: {})
    monkeypatch.setattr(writer, "narration", lambda *a, **k: pytest.fail("Completed review was regenerated"))
    monkeypatch.setattr(writer, "edit", lambda *a, **k: pytest.fail("Per-section edit was repeated"))
    monkeypatch.setattr(writer, "bridges", lambda *a: {})
    editorial = []
    monkeypatch.setattr(writer, "episode_edit", lambda *a: editorial.append(a[-1]) or a[-1])
    monkeypatch.setattr(writer, "thumbnail_concepts", lambda *a: [])
    monkeypatch.setattr(writer, "ask", lambda *a, **k: {
        "titles": ["2 Movies Worth Watching", "Two Stories Worth Seeing"],
        "hook": "Two movie recommendations.", "description": "Two stories.",
        "thumbnail_texts": ["Watch These", "Two Picks", "Movie Night"], "tags": ["movies"],
        "subscribe": {"theme": "begging", "text": "Like and subscribe."}})
    result = writer.write("2 Movies Worth Watching", "Stories", films, drafts=script["sections"])
    assert len(editorial) == 1
    assert [(s["kind"], s["film"], s["paragraphs"]) for s in result["sections"]] == [
        (s["kind"], s["film"], s["paragraphs"]) for s in script["sections"]]


def test_workflow_separates_critical_stages_and_bounds_parallelism():
    path = Path(__file__).resolve().parents[1]/".github/workflows/generate-video.yml"
    workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    jobs = workflow["jobs"]
    assert {"sources", "script", "finalize", "voice-leader", "voice", "produce"} <= jobs.keys()
    assert "sources" in jobs["script"]["needs"] and "!cancelled()" in jobs["script"]["if"]
    assert "needs.plan.result" not in jobs["script"]["if"]
    assert jobs["plan"]["continue-on-error"] == "true"
    assert jobs["script"]["strategy"]["fail-fast"] == "false"
    assert "4" in jobs["script"]["strategy"]["max-parallel"]
    assert jobs["script"]["env"]["VOICE_WARM"] == "false"
    assert jobs["script"]["env"]["EPISODE_PLAN_CACHE_ONLY"] == "true"
    assert "script" in jobs["finalize"]["needs"]
    assert "finalize" in jobs["voice-leader"]["needs"]
    assert "voice-leader" in jobs["voice"]["needs"]
    assert "voice" in jobs["produce"]["needs"]
    assert "needs.voice.result == 'success'" in jobs["produce"]["if"]
    assert jobs["produce"]["env"]["PRODUCTION_PHASE"] == "render"
    assert jobs["voice"]["env"]["OLLAMA_STAGE_MODE"] == "off"
    assert jobs["produce"]["env"]["OLLAMA_STAGE_MODE"] == "serve-only"
    for name in ("sources", "script", "finalize", "voice-leader", "voice", "produce"):
        assert "CHECKPOINT_SCOPE" in jobs[name]["env"]
        assert any(s.get("uses") == "./.github/actions/resilient-production" for s in jobs[name]["steps"])
    # Verify the workflow dependency graph has no cycles.
    visited, visiting = set(), set()
    def visit(name):
        if name in visited:
            return
        assert name not in visiting
        visiting.add(name)
        needs = jobs[name].get("needs", [])
        for parent in [needs] if isinstance(needs, str) else needs:
            assert parent in jobs
            visit(parent)
        visiting.remove(name)
        visited.add(name)
    for name in jobs:
        visit(name)

def phase_context(ctx):
    ctx.items = []
    ctx.content_type = "movie"
    ctx.ceiling = 2160
    ctx.spec = SimpleNamespace(target=300, minimum=225, maximum=375, automatic=True)
    ctx.max_beat = 7
    ctx.expected_breaks = 35
    ctx.narrator = "warguy"
    ctx.script_model = "gemma4:12b"
    ctx.research = SimpleNamespace()
    return ctx


def test_finalization_executes_shared_cli_without_download_or_voice_generation(environment, monkeypatch):
    from movie_pipeline import cli, script as writing, footage, voice
    prepared(environment)
    ctx = phase_context(environment)
    episode = script_for(ctx)
    for section in episode["sections"]:
        stages.save_draft(ctx, stages.section_part(section), {"sections": [section]})
    calls = []
    class Writer:
        model = "same-selected-model"
        def __init__(self, **kwargs):
            pass
        def write(self, *args, **kwargs):
            calls.append(kwargs["drafts"])
            result = copy.deepcopy(episode)
            result["package"]["thumbnail_version"] = 2
            return result
        def refresh_editorial(self, *args, **kwargs):
            return args[-1]
        def unload(self):
            pass
    monkeypatch.setattr(writing, "Writer", Writer)
    monkeypatch.setattr(cli, "setup_run", lambda *a: ctx)
    monkeypatch.setattr(footage, "download", lambda *a: pytest.fail("Finalizer downloaded video"))
    monkeypatch.setattr(voice, "Narrator", lambda *a, **k: pytest.fail("Finalizer recorded speech"))
    monkeypatch.setenv("PRODUCTION_PHASE", "finalize")
    cli.produce("Two recommendations", "Stories", "One (2025); Two (2026)", Path("work/jobs"), Path("output"))
    assert len(calls) == 1 and calls[0] == episode["sections"]
    assert stages.load_final(ctx)["package"]["title"] == episode["package"]["title"]
    assert not (stages.ROOT/"voices").exists()


def test_render_phase_never_falls_back_to_full_writing_or_full_tts(environment, monkeypatch):
    from movie_pipeline import cli, script as writing, footage, voice
    prepared(environment)
    ctx = phase_context(environment)
    stages.save_final(ctx, script_for(ctx))
    monkeypatch.setattr(cli, "setup_run", lambda *a: ctx)
    monkeypatch.setattr(writing, "Writer", lambda *a, **k: pytest.fail("Render rewrote the script"))
    monkeypatch.setattr(footage, "download", lambda *a, **k: pytest.fail("Render fetched sources again"))
    monkeypatch.setattr(voice, "Narrator", lambda *a, **k: pytest.fail("Render regenerated narration"))
    monkeypatch.setenv("PRODUCTION_PHASE", "render")
    with pytest.raises(PipelineError, match="missing"):
        cli.produce("Two recommendations", "Stories", "One (2025); Two (2026)", Path("work/jobs"), Path("output"))


def test_voice_contract_rejects_backend_drift(environment):
    from movie_pipeline import stage_voice
    expected = {"reference_sha256": stages.file_hash(environment.reference),
                "tts_model": "original", "backend": "gemini", "route_files": {}}
    with pytest.raises(PipelineError, match="speaker or model"):
        stage_voice._check_contract(environment, expected)


def test_binding_changes_when_run_code_inputs_or_reference_change(tmp_path, monkeypatch):
    from movie_pipeline import core
    reference = tmp_path/"voice.ogg"
    reference.write_bytes(b"first voice")
    monkeypatch.setattr(core, "voice_reference", lambda *a: reference)
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_SHA", "first")
    first = stages.binding()
    for field in ("GITHUB_SHA", "GITHUB_RUN_ID", "VIDEO_TITLE", "NARRATION_SPEED", "GEMINI_TTS_MODEL"):
        old = __import__("os").environ.get(field)
        monkeypatch.setenv(field, "different")
        assert stages.binding() != first
        if old is None:
            monkeypatch.delenv(field)
        else:
            monkeypatch.setenv(field, old)
    reference.write_bytes(b"other voice")
    assert stages.binding() != first


def test_source_packet_does_not_redact_ordinary_boolean_words(environment, monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    stages.write_packet(stages.ROOT/"final/prose.json", {"text": "A false accusation."})
    assert stages.read_packet(stages.ROOT/"final/prose.json")["text"] == "A false accusation."

def test_heavy_analysis_is_only_required_by_the_renderer(environment):
    source = prepared(environment)
    data = stages.read_packet(stages.ROOT/"sources/prepared.json")
    descriptor = data["sidecars"][str(source.with_suffix(".gemini-video.json"))]
    artifact = Path(descriptor["artifact"])
    assert artifact.is_file() and "windows" not in descriptor
    artifact.write_text("damaged analysis")
    # Review writers do not need the transferred embedding/analysis payload.
    assert stages.load_prepared(environment)["films"] == environment.films
    with pytest.raises(PipelineError, match="Source-analysis transfer"):
        stages.load_prepared(environment, media=True)

def test_recovery_scope_keeps_other_cached_jobs_out(environment):
    from scripts import checkpoint_snapshot as snapshots
    other = Path("work/jobs")/("0"*20)
    other.mkdir(parents=True)
    (other/"script.json").write_text('{"unrelated":true}')
    (environment.work/"script.json").write_text('{"current":true}')
    files = snapshots.candidates(Path.cwd(), only_job=environment.work.name)
    assert files and all(path.parts[2] == environment.work.name for path in files)
    with pytest.raises(ValueError):
        snapshots.candidates(Path.cwd(), only_job="../models")

@pytest.mark.parametrize("code,expected", [(0, 0), (23, 0), (143, 143)])
def test_optional_outline_failure_is_advisory_but_cancellation_is_preserved(tmp_path, code, expected):
    import subprocess
    import os
    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path/"scripts"
    scripts.mkdir()
    (scripts/"produce_guarded.sh").write_text(f"#!/bin/bash\nexit {code}\n")
    result = subprocess.run(["bash", str(root/"scripts/optional_plan.sh")], cwd=tmp_path,
                            env={**os.environ, "OPTIONAL_PLAN_SECONDS": "2"},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == expected, result.stderr
    if code != 143:
        receipt = json.loads((tmp_path/"work/runner-diagnostics/outline-result.json").read_text())
        assert receipt["exit_code"] == code
        assert receipt["status"] == ("completed" if code == 0 else "unavailable")


def test_optional_outline_deadline_finishes_before_hosted_job_timeout(tmp_path):
    import subprocess
    import os
    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path/"scripts"
    scripts.mkdir()
    (scripts/"produce_guarded.sh").write_text("#!/bin/bash\nsleep 30\n")
    result = subprocess.run(["bash", str(root/"scripts/optional_plan.sh")], cwd=tmp_path,
                            env={**os.environ, "OPTIONAL_PLAN_SECONDS": "1"},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0
    receipt = json.loads((tmp_path/"work/runner-diagnostics/outline-result.json").read_text())
    assert receipt["exit_code"] == 124 and receipt["status"] == "unavailable"
    assert "warning" in result.stdout


def test_optional_outline_budget_is_inside_the_same_required_resource_guard():
    workflow=yaml.load((Path(__file__).resolve().parents[1]/".github/workflows/generate-video.yml").read_text(),
                       Loader=yaml.BaseLoader)
    plan=workflow["jobs"]["plan"]
    command=next(s["with"]["command-json"] for s in plan["steps"]
                 if s.get("name")=="Create optional episode plan")
    assert json.loads(command) == ["python", "-m", "scripts.runner_guard", "--log-dir",
                                  "work/runner-diagnostics", "--", "bash", "scripts/optional_plan.sh"]
    assert int(plan["env"]["OPTIONAL_PLAN_SECONDS"]) < int(plan["timeout-minutes"])*60
