"""Real archive round-trips for preparation/render handoffs; no model calls."""
import json
from pathlib import Path
import tarfile
import pytest

from scripts import checkpoint_snapshot as checkpoints
from scripts import story_handoff as handoff


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.setenv("GITHUB_SHA", "a"*40)
    workspace = tmp_path/"source"
    work = workspace/"work"/"jobs"/("b"*20)
    work.mkdir(parents=True)
    script = {"package": {"title": "Two stories", "api_key": "never-copy-this"},
              "sections": [{"kind": "intro", "paragraphs": ["One concrete opening."]},
                           {"kind": "film", "film": 0,
                            "paragraphs": ["Number 1: Example.", "A driver follows a stolen van."]}]}
    (work/"script.json").write_text(json.dumps(script))
    handoff.mark_ready(work, scene_titles=["Example"])
    return workspace, work


def test_reviewed_script_roundtrip_is_complete_scoped_and_scrubbed(prepared, tmp_path):
    workspace, work = prepared
    unrelated = workspace/"work"/"jobs"/("c"*20)
    unrelated.mkdir()
    (unrelated/"script.json").write_text('{"unrelated":true}')
    models = workspace/"work"/"models"
    models.mkdir()
    (models/"weights.bin").write_bytes(b"not a handoff")
    archive = tmp_path/"story.tar.gz"
    manifest = handoff.create_archive(workspace, archive)
    assert all(not row["path"].startswith("work/jobs/"+"c"*20) for row in manifest["files"])
    assert all("models" not in row["path"] for row in manifest["files"])
    destination = tmp_path/"destination"
    assert handoff.restore_archive(destination, archive) >= 2
    restored = destination/"work"/"jobs"/work.name
    receipt = handoff.validate_ready(restored)
    assert receipt["job_key"] == work.name
    assert receipt["scene_context_titles"] == ["Example"]
    script = json.loads((restored/"script.json").read_text())
    assert script["sections"][1]["paragraphs"][1] == "A driver follows a stolen van."
    assert "api_key" not in script["package"]


def test_reviewed_story_replaces_only_the_same_job_old_cached_json(prepared, tmp_path):
    workspace, work = prepared
    archive = tmp_path/"story.tar.gz"
    handoff.create_archive(workspace, archive)
    destination = tmp_path/"destination"
    target = destination/"work"/"jobs"/work.name
    target.mkdir(parents=True)
    (target/"script.json").write_text('{"stale":true}')
    speech = target/"speech"
    speech.mkdir()
    (speech/"existing.wav").write_bytes(b"existing state")
    handoff.restore_archive(destination, archive)
    assert handoff.validate_ready(target)
    assert (speech/"existing.wav").read_bytes() == b"existing state"


@pytest.mark.parametrize("field,value", [("GITHUB_RUN_ID", "99"), ("GITHUB_SHA", "d"*40)])
def test_handoff_cannot_silently_cross_run_or_code_revision(prepared, monkeypatch, field, value):
    _, work = prepared
    monkeypatch.setenv(field, value)
    with pytest.raises(ValueError, match="another run or code"):
        handoff.validate_ready(work)


def test_changed_or_partial_script_is_rejected_before_archive_publication(prepared, tmp_path):
    workspace, work = prepared
    (work/"script.json").write_text('{"sections":[]}')
    archive = tmp_path/"story.tar.gz"
    with pytest.raises(ValueError):
        handoff.create_archive(workspace, archive)
    assert not archive.exists()


def test_story_handoff_rejects_a_symlink_destination(prepared, tmp_path):
    workspace, work = prepared
    archive = tmp_path/"story.tar.gz"
    handoff.create_archive(workspace, archive)
    destination = tmp_path/"destination"
    destination.mkdir()
    outside = tmp_path/"outside"
    outside.mkdir()
    (destination/"work").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        handoff.restore_archive(destination, archive)
    assert not list(outside.iterdir())


def test_job_scoping_rejects_traversal_and_does_not_depend_on_first_128_jobs(prepared):
    workspace, work = prepared
    for index in range(130):
        (workspace/"work"/"jobs"/f"{index:020x}").mkdir(exist_ok=True)
    assert any(path.parts[2] == work.name for path in checkpoints.candidates(workspace, only_job=work.name))
    with pytest.raises(ValueError, match="invalid_job_scope"):
        checkpoints.candidates(workspace, only_job="../outside")


def test_preparation_and_final_production_share_quality_and_free_only_settings():
    import yaml
    config = yaml.load(Path(".github/workflows/generate-video.yml").read_text(), Loader=yaml.BaseLoader)
    story, produce = config["jobs"]["sources"], config["jobs"]["produce"]
    assert "footage" in story["needs"] and "finalize" in produce["needs"] and "voice" in produce["needs"]
    assert "needs.voice.result == 'success'" in produce["if"]
    assert story["env"]["PRODUCTION_PHASE"] == "sources"
    assert "STORY_HANDOFF_REQUIRED" in produce["env"]
    for key in ("TTS_MODEL", "SCRIPT_MODEL", "NARRATOR", "NARRATION_SPEED", "TRY_4K",
                "GEMINI_FREE_ONLY", "GEMINI_TEXT_MODEL", "GEMINI_VISION_MODEL"):
        assert story["env"][key] == produce["env"][key]
    assert story["env"]["GEMINI_FREE_ONLY"] == "true"
    assert all("PRO" not in value for key,value in story["env"].items() if key.startswith("GEMINI_API"))
    assert any(step.get("uses") == "./.github/actions/resilient-production" for step in story["steps"])
    assert any(step.get("uses") == "./.github/actions/resilient-production" for step in produce["steps"])


def test_cli_story_stage_is_required_production_work_not_an_optional_warmup(monkeypatch, tmp_path):
    from unittest.mock import Mock
    from movie_pipeline import cli
    produce, warm = Mock(), Mock()
    monkeypatch.setattr(cli, "produce", produce)
    monkeypatch.setattr(cli, "warm", warm)
    monkeypatch.setattr("sys.argv", ["cli", "--stage", "story", "--title", "Two stories",
                                  "--brief", "Concrete plots", "--movies", "A (2025); B (2026)",
                                  "--work", str(tmp_path/"jobs"), "--output", str(tmp_path/"output")])
    assert cli.main() == 0
    assert produce.call_args.kwargs == {"story_only": True}
    warm.assert_not_called()
    produce.side_effect = ValueError("Invalid story")
    assert cli.main() == 1


def test_producer_rejects_a_missing_required_handoff_before_downloading(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from movie_pipeline import cli, footage
    work = tmp_path/("b"*20)
    work.mkdir()
    monkeypatch.setenv("STORY_HANDOFF_REQUIRED", "true")
    monkeypatch.setattr(cli, "setup_run", lambda *args: SimpleNamespace(work=work))
    download = Mock()
    monkeypatch.setattr(footage, "download", download)
    with pytest.raises(FileNotFoundError):
        cli.produce("Two", "", "A (2025); B (2026)", tmp_path, tmp_path/"output")
    download.assert_not_called()


def test_phased_request_keeps_its_identity_when_provider_availability_changes(monkeypatch):
    from movie_pipeline import cli
    state = {"backend": "gemini", "text_model": "configured-model", "free_only": True,
             "voice_fingerprints": {"WARGUY": "voice-a"}}
    monkeypatch.setattr(cli, "ai_configuration", lambda: dict(state))
    monkeypatch.setenv("STORY_PHASED_RUN", "true")
    first = cli.ai_cache_configuration()
    state["backend"] = "local"
    assert cli.ai_cache_configuration() == first
    state["text_model"] = "different-model"
    assert cli.ai_cache_configuration() != first
    state["text_model"] = "configured-model"
    state["voice_fingerprints"] = {"WARGUY": "different-voice"}
    assert cli.ai_cache_configuration() != first
    monkeypatch.setenv("STORY_PHASED_RUN", "false")
    assert cli.ai_cache_configuration()["backend"] == "local"


def test_story_artifact_does_not_copy_even_verified_cached_audio(prepared, tmp_path):
    import hashlib
    import wave
    workspace, work = prepared
    speech = work/"speech"
    speech.mkdir()
    audio = speech/(("f"*20)+".wav")
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"\\0\\0"*8000)
    checks = work/"speech-checks"
    checks.mkdir()
    (checks/(("f"*20)+".verified.json")).write_text(json.dumps({
        "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
        "cues": [{"start": 0, "end": 1, "text": "fixture"}]}))
    manifest = handoff.create_archive(workspace, tmp_path/"story.tar.gz")
    assert not any(row["path"].endswith(".wav") for row in manifest["files"])
    assert manifest["skipped"]["audio_not_requested"] >= 1


@pytest.mark.parametrize("setting", ["true", "false"])
def test_public_tokenizer_flag_does_not_rewrite_narration_in_the_handoff(
        prepared, tmp_path, monkeypatch, setting):
    workspace, work = prepared
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", setting)
    monkeypatch.setenv("AN_API_KEY", "private-credential-value")
    script = json.loads((work/"script.json").read_text())
    script["sections"][1]["paragraphs"][1] = "A false accusation becomes a true story."
    (work/"script.json").write_text(json.dumps(script))
    handoff.mark_ready(work, scene_titles=["Example"])
    archive = tmp_path/"story.tar.gz"
    handoff.create_archive(workspace, archive)
    destination = tmp_path/"restored"
    handoff.restore_archive(destination, archive)
    result = json.loads((destination/"work"/"jobs"/work.name/"script.json").read_text())
    assert result["sections"][1]["paragraphs"][1] == "A false accusation becomes a true story."
    assert checkpoints.redact("private-credential-value") == "[REDACTED]"
