"""Observed production regressions: rank formatting, story roles, cards and composition."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import json
import numpy as np
import pytest
from PIL import Image, ImageDraw

from movie_pipeline.voice import speech_check
from movie_pipeline.story_review import review_script, concise_intro, prose_findings
from movie_pipeline.editorial_quality import source_evidence
from movie_pipeline import shots, previews, moments, thumbnail_studio as studio
from movie_pipeline.window_review import clean_window


@pytest.fixture(autouse=True)
def isolated_window_frames(monkeypatch):
    """Deterministic pictures for policy tests; one separate test uses real FFmpeg."""
    from movie_pipeline import window_review
    actual_decoder = window_review.decode_window
    def fixture_decoder(path, start, seconds, still=False):
        for point in window_review.sample_points(start, seconds, still):
            yield point, shots.get_frame(path, point)
    monkeypatch.setattr(window_review, "decode_window", fixture_decoder)
    return actual_decoder


@pytest.mark.parametrize("title", ["Reacher", "Adolescence", "Dr. Strangelove", "The Night Manager",
                                   "1917", "A Clockwork Orange"])
def test_asr_number_label_formatting_keeps_the_exact_rank_and_title(title):
    verdict = speech_check(f"Number 1: {title}.", [{"start": 0, "end": 3, "text": f"1. {title}"}])
    assert verdict["accepted"], verdict
    assert verdict["rank_label_normalized"]
    assert verdict["coverage"] == verdict["precision"] == 1


@pytest.mark.parametrize("heard", ["2. Reacher", "1.", "1. Rachel", "1. Arrival",
                                   "1. Reacher thanks for watching", "Reacher"])
def test_rank_normalization_never_accepts_wrong_title_rank_or_extra_speech(heard):
    assert not speech_check("Number 1: Reacher.", [{"start": 0, "end": 3, "text": heard}])["accepted"]


def test_rank_normalization_does_not_discard_words_from_a_review():
    expected = "Number 1: Reacher. A retired soldier investigates a murder in a small town."
    heard = "1. Reacher."
    assert not speech_check(expected, [{"start": 0, "end": 3, "text": heard}])["accepted"]


def episode():
    return {"sections": [{"kind": "intro", "paragraphs": [
        "Five stories about people hiding dangerous secrets.",
        "They will change everything you think about television.",
        "Every recommendation is worth watching."]},
        {"kind": "film", "film": 0, "paragraphs": [
            "Number 1: Cedar House.", "Vince owns the restaurant and Jake brings his debts."],
         "delivery": ["hype", "dramatic"]}], "package": {}}


def evidence():
    return [{"title": "Cedar House", "overview":
             "Jake owns a restaurant. His brother Vince returns with debts.",
             "characters": ["Vince", "Jake"],
             "character_context": "Jake is the restaurateur. Vince is his indebted brother."}]


def test_final_review_receives_roles_and_adopts_a_quoted_role_correction(tmp_path):
    writer = SimpleNamespace(model="test", cache_dir=tmp_path, ask=Mock(return_value={"reviews": [{
        "id": 1, "issue": "The brothers' roles were reversed.",
        "paragraphs": ["Number 1: Cedar House.",
                       "Jake owns a restaurant, and his brother Vince brings his debts back home."],
        "source_quotes": ["Jake owns a restaurant. His brother Vince returns with debts."]}]}))
    before = episode()
    saved = deepcopy(before)
    result = review_script(writer, "One crime show", "", evidence(), before)
    assert before == saved
    assert result["sections"][1]["paragraphs"][1].startswith("Jake owns")
    assert result["sections"][1]["delivery"] == ["hype", "dramatic"]
    assert result["package"]["story_review"]["adopted_sections"][0]["id"] == 1
    assert "character_context" in writer.ask.call_args.args[0]
    assert "first cast member" in writer.ask.call_args.args[0]
    writer.ask.reset_mock()
    again = review_script(writer, "One crime show", "", evidence(), result)
    assert again == result
    writer.ask.assert_not_called()


@pytest.mark.parametrize("quotes,title,body", [
    (["A fabricated quotation about two brothers."], "Cedar House", "Unsupported."),
    (["Jake owns a restaurant."], "Wrong Show", "Wrong production."),
    ([], "Cedar House", "Unanchored."),
])
def test_invalid_final_story_revision_retains_the_complete_review(quotes, title, body):
    writer = SimpleNamespace(model="test", cache_dir=None, ask=Mock(return_value={"reviews": [{
        "id": 1, "issue": "edit", "paragraphs": [f"Number 1: {title}.", body],
        "source_quotes": quotes}]}))
    original = episode()
    result = review_script(writer, "One show", "", evidence(), original)
    assert result["sections"][1] == original["sections"][1]
    assert not result["package"]["story_review"]["adopted_sections"]


def test_model_outage_is_nonfatal_and_never_reported_as_verified():
    writer = SimpleNamespace(model="test", cache_dir=None, ask=Mock(side_effect=ValueError("offline")))
    result = review_script(writer, "One show", "", evidence(), episode())
    assert result["sections"][1]["paragraphs"]
    assert result["package"]["story_review"]["status"] == "unavailable"


def test_role_evidence_is_not_replaced_by_a_cast_list_or_visual_plan():
    film = evidence()[0] | {"episode_plan": {"group": "Both brothers run the restaurant."}}
    packet = source_evidence(film)
    assert packet["source_story"]["character_context"].startswith("Jake")
    assert "episode_plan" not in packet["source_story"]


def test_intro_compaction_keeps_complete_sentences_and_handles_abbreviations():
    long = "A very long but complete sentence " + "with useful detail "*25 + "."
    assert concise_intro([long]) == [long]
    assert len(concise_intro(episode()["sections"][0]["paragraphs"])[0].split(". ")) <= 2
    assert concise_intro(["Dr. Ada has vanished. Her brother follows her into a locked ward."]) == [
        "Dr. Ada has vanished. Her brother follows her into a locked ward."]


def test_editorial_feedback_is_not_an_adjective_replacement_engine():
    assert prose_findings(["The appeal lies in how it explores significant themes."])
    assert prose_findings(["An action-packed montage highlights the danger."])
    assert not prose_findings(["Compelling evidence points the detective toward a locked warehouse."])


@pytest.mark.parametrize("text", ['"THRILLING"\n****', "FROM THE DIRECTORS OF DAYBREAKERS",
                                  "THE DIRECTORS OF SNATCH", "★★★★"])
def test_actual_promotional_card_patterns_are_rejected(text):
    assert shots.text_card_kind(text) in {"promo", "rating"}


def test_selected_window_checks_beyond_the_midpoint_and_caches_frames(monkeypatch):
    monkeypatch.setattr("movie_pipeline.window_review.shutil.which", lambda command: "/usr/bin/tesseract")
    seen = []
    def frame(path, second):
        seen.append(second)
        picture = Image.new("RGB", (640, 360), "gray")
        picture.info["tick"] = second
        return picture
    monkeypatch.setattr(shots, "get_frame", frame)
    # New copies/crops discard info, so make the second inspected frame a credit.
    read = Mock(side_effect=["", '"THRILLING"\n****'])
    monkeypatch.setattr(shots, "frame_text", read)
    selector = SimpleNamespace(titles={})
    assert clean_window(selector, Path("source.mp4"), 10, 6) is False
    assert len(seen) == 2
    assert selector.window_review["rejected_windows"][0]["kind"] == "promo"
    assert clean_window(selector, Path("source.mp4"), 10, 6) is False
    assert len(seen) == 2


def test_unavailable_ocr_is_explicitly_unavailable_not_claimed_clean(monkeypatch):
    monkeypatch.setattr("movie_pipeline.window_review.shutil.which", lambda command: None)
    selector = SimpleNamespace()
    assert clean_window(selector, Path("source.mp4"), 2, 4)
    assert selector.window_review["checked_windows"] == 0
    assert selector.window_review["unavailable_windows"] == 1


def test_preview_retries_other_windows_after_actual_interval_rejects_a_card():
    source = Path("source.mp4")
    selector = SimpleNamespace(
        card_kind=lambda *args: None,
        relevance=lambda *args: np.array([.8, .2]),
        window_clean=lambda path, start, seconds, **kwargs: start >= 20,
    )
    result = previews.choose_preview(selector, [source], {str(source): [
        {"start": 4, "end": 12, "motion": 20},
        {"start": 24, "end": 32, "motion": 20}]}, "An action moment", 4, True)
    assert result["start"] >= 20


def test_native_window_cannot_override_a_rejected_promotional_interval():
    selector = SimpleNamespace(window_clean=lambda *args: False)
    assert moments._usable(selector, {"source": "source.mp4", "start": 2, "duration": 5}, {}) is False


def test_new_thumbnail_designs_use_full_bleed_not_a_padded_portrait_strip(monkeypatch):
    image = Image.new("RGB", (600, 1000), "#28384d")
    ImageDraw.Draw(image).ellipse((140, 70, 400, 400), fill="#dcc5b0")
    candidate = studio.Candidate(image, 0, "publicity-fallback", score=8)
    candidate.face = (140, 70, 260, 330)
    candidate.notes = {"good_face": True, "face_quality": 4}
    # Portrait-strip behavior is forbidden specifically in options 3–10.
    monkeypatch.setattr("movie_pipeline.thumbnail_checks.group_safe_crop",
                        lambda *args, **kwargs: pytest.fail("must use a focal full-bleed crop"))
    output, chosen, report = studio._alternative_design(
        [candidate], [], [], 3, studio.GENRE_PROFILES["action"], "blockbuster")
    assert output.size == (1280, 720) and chosen == [candidate]
    assert report["attempts"] <= 24


def test_thumbnail_duplicates_are_a_penalty_not_an_invisible_success():
    image = Image.new("RGB", (1280, 720), "#304a80")
    ImageDraw.Draw(image).rectangle((100, 100, 600, 650), fill="#ebbf90")
    candidate = studio.Candidate(image, 0, "publicity", score=8)
    fresh, _ = studio._composition_score(image, [candidate], [], [])
    reused, report = studio._composition_score(image, [candidate], [candidate], [image.copy()])
    assert reused < fresh
    assert report["near_duplicate_designs"] == 1


def test_visual_pause_does_not_relax_or_fake_native_dialogue_checks():
    candidate = {"source": "source.mp4", "start": 10, "duration": 6,
                 "coherent_start": 10, "coherent_end": 16, "semantic_strength": .1}
    result = moments.visual_beat(candidate)
    assert result["muted"] is True and result["cues"] == []
    assert result["native_verified"] is False and result["visual_only"] is True
    assert result["start"] == 10 and result["duration"] == 6
    assert moments.visual_beat(candidate | {"semantic_strength": 0}) is None
    assert moments.visual_beat(candidate | {"duration": 12}) is None
    assert moments.visual_beat(candidate | {"coherent_end": 14}) is None


def test_ordinary_in_world_writing_is_not_a_promotional_card(monkeypatch):
    monkeypatch.setattr("movie_pipeline.window_review.shutil.which", lambda command: "/usr/bin/tesseract")
    monkeypatch.setattr(shots, "get_frame", lambda *args: Image.new("RGB", (640, 360), "gray"))
    monkeypatch.setattr(shots, "frame_text", lambda image: "The missing witness was last seen near the railway station.")
    selector = SimpleNamespace(titles={})
    assert clean_window(selector, Path("source.mp4"), 5, 4)
    assert selector.window_review["rejected_windows"] == []


def test_short_review_slate_does_not_need_a_hardcoded_review_adjective():
    from movie_pipeline.window_review import text_slate
    picture = Image.new("RGB", (640, 360), "#101827")
    draw = ImageDraw.Draw(picture)
    draw.text((245, 170), "EXTRAORDINARY", fill="white")
    assert text_slate(picture, "EXTRAORDINARY")
    assert not text_slate(picture, "The missing witness was seen near the station.")
    busy = Image.fromarray(np.random.default_rng(17).integers(0, 256, (360, 640, 3), dtype=np.uint8))
    assert not text_slate(busy, "EXTRAORDINARY")


def test_subsecond_card_between_old_one_second_samples_is_detected(monkeypatch):
    monkeypatch.setattr("movie_pipeline.window_review.shutil.which", lambda command: "/usr/bin/tesseract")
    def frame(path, second):
        # 0.55-second insert falls between the old sample positions.
        return Image.new("RGB", (640, 360), "white" if 11.8 <= second <= 12.35 else "#566f86")
    monkeypatch.setattr(shots, "get_frame", frame)
    monkeypatch.setattr(shots, "frame_text",
                        lambda picture: '"EXTRAORDINARY"' if picture.getpixel((0, 0)) == (255, 255, 255) else "")
    selector = SimpleNamespace(titles={})
    assert clean_window(selector, Path("source.mp4"), 7.5, 5) is False
    assert 11.8 <= selector.window_review["rejected_windows"][0]["at"] <= 12.35


def test_relative_loudness_rank_cannot_turn_a_quiet_closeup_into_the_strongest_hook():
    from movie_pipeline.editorial_quality import peak_rank
    quiet = {"semantic_strength": .0369, "intensity": .9669, "score": .63}
    event = {"semantic_strength": .085, "intensity": .65, "score": .62}
    assert peak_rank(event) > peak_rank(quiet)
    # No semantic-evidence quota: limited footage still has a deterministic order.
    assert isinstance(peak_rank({"semantic_strength": -.02, "intensity": .4}), float)


def test_unavailable_original_audio_can_still_allow_one_music_backed_pause_inside_a_review(monkeypatch, tmp_path):
    from movie_pipeline import core
    source = Path("source.mp4")
    rows = [{"source": str(source), "start": n*10, "duration": 6,
             "coherent_start": n*10, "coherent_end": n*10+6,
             "semantic_strength": .1, "intensity": .8, "score": .5} for n in range(4)]
    monkeypatch.setattr(moments, "candidates", lambda *args: rows)
    monkeypatch.setattr(moments, "select_opening", lambda *args: ([], {}))
    monkeypatch.setattr(moments, "_enrich", lambda *args: None)
    monkeypatch.setattr(core, "duration", lambda *args: 20)
    selector = SimpleNamespace(identity_relevance=lambda *args: np.ones(4),
                               card_kind=lambda *args: None)
    sections = [{"kind": "film", "film": 0, "rank_intro_version": 1,
                 "paragraphs": ["Number 1: Example.", "A driver steals a van.", "The gang follows him."]}]
    plan = moments.plan_episode(selector, [[source]], {str(source): []}, [{"title": "Example"}],
                                sections, {(0, 1): Path("one.wav"), (0, 2): Path("two.wav")},
                                {}, None, tmp_path)
    assert plan["previews"][0]["visual_only"] is True
    assert len(plan["inserts"][0]) == 1
    assert all(c["muted"] and not c["native_verified"] for c in plan["inserts"][0].values())


def test_replacing_source_bytes_invalidates_interval_ocr_cache(monkeypatch, tmp_path):
    monkeypatch.setattr("movie_pipeline.window_review.shutil.which", lambda command: "/usr/bin/tesseract")
    source = tmp_path/"source.mp4"
    source.write_bytes(b"old source")
    monkeypatch.setattr(shots, "get_frame", lambda *args: Image.new("RGB", (640, 360), "#667788"))
    read = Mock(return_value="")
    monkeypatch.setattr(shots, "frame_text", read)
    selector = SimpleNamespace(titles={})
    assert clean_window(selector, source, 3, .2)
    calls = read.call_count
    replacement = tmp_path/"new.mp4"
    replacement.write_bytes(b"new source")
    replacement.replace(source)
    read.return_value = '"EXTRAORDINARY"'
    assert clean_window(selector, source, 3, .2) is False
    assert read.call_count > calls


def test_corner_channel_branding_does_not_turn_a_clean_dark_scene_into_a_slate(monkeypatch):
    monkeypatch.setattr("movie_pipeline.window_review.shutil.which", lambda command: "/usr/bin/tesseract")
    picture = Image.new("RGB", (640, 360), "#101827")
    ImageDraw.Draw(picture).rectangle((300, 2, 420, 28), fill="white")
    monkeypatch.setattr(shots, "get_frame", lambda *args: picture)
    def ocr(crop):
        assert crop.getpixel((350, 5)) != (255, 255, 255)
        return ""
    monkeypatch.setattr(shots, "frame_text", ocr)
    selector = SimpleNamespace(titles={})
    assert clean_window(selector, Path("source.mp4"), 4, 3)
    assert selector.window_review["rejected_windows"] == []


def test_missing_story_evidence_never_triggers_unanchored_model_verification():
    writer = SimpleNamespace(model="test", cache_dir=None, ask=Mock())
    result = review_script(writer, "One show", "", [{"title": "Cedar House"}], episode())
    writer.ask.assert_not_called()
    assert result["package"]["story_review"]["status"] == "limited_material"


def test_an_unavailable_prior_edit_does_not_consume_a_second_model_stage():
    writer = SimpleNamespace(model="test", cache_dir=None, ask=Mock())
    result = review_script(writer, "One show", "", evidence(), episode(), allow_model=False)
    writer.ask.assert_not_called()
    assert result["package"]["story_review"]["status"] == "prior_episode_edit_unavailable"


def test_final_story_pass_can_replace_an_abstract_hook_with_an_evidence_backed_setup():
    draft = episode()
    draft["sections"][0]["paragraphs"] = ["These stories challenge the nature of existence."]
    opening = ["Jake owns a restaurant. His brother returns with debts."]
    writer = SimpleNamespace(model="test", cache_dir=None, ask=Mock(return_value={
        "reviews": [], "opening": {"paragraphs": opening,
                                  "source_quotes": ["Jake owns a restaurant. His brother Vince returns with debts."]}}))
    result = review_script(writer, "One crime story", "", evidence(), draft)
    assert result["sections"][0]["paragraphs"] == opening
    assert result["package"]["story_review"]["opening_revision"]["adopted"]
    assert "Also review the opening" in writer.ask.call_args.args[0]
    writer.ask.reset_mock()
    assert review_script(writer, "One crime story", "", evidence(), result) == result
    writer.ask.assert_not_called()


def test_unsourced_hook_revision_retains_the_complete_original_hook():
    draft = episode()
    draft["sections"][0]["paragraphs"] = ["One story about a family business in trouble."]
    writer = SimpleNamespace(model="test", cache_dir=None, ask=Mock(return_value={
        "reviews": [], "opening": {"paragraphs": ["A spaceship lands in the restaurant."],
                                  "source_quotes": ["Invented spaceship attack."]}}))
    result = review_script(writer, "One crime story", "", evidence(), draft)
    assert result["sections"][0]["paragraphs"] == draft["sections"][0]["paragraphs"]
    assert not result["package"]["story_review"]["opening_revision"]["adopted"]


def test_selected_interval_decoder_reads_real_frames_and_short_intervals(isolated_window_frames, tmp_path):
    import subprocess
    source = tmp_path/"blue.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=30",
                    "-t", "2", "-c:v", "libx264", "-threads", "1", str(source)],
                   check=True, timeout=20)
    frames = list(isolated_window_frames(source, .2, 1.2))
    assert len(frames) == 3
    assert [p for p, _ in frames] == pytest.approx([.2, .6, 1.0])
    for _, picture in frames:
        red, green, blue = picture.getpixel((100, 100))
        assert blue > red+150 and blue > green+150
    short = list(isolated_window_frames(source, .2, .1))
    assert len(short) == 1


def test_known_bad_frame_stays_blocked_after_optional_budget_expires(monkeypatch):
    monkeypatch.setattr("movie_pipeline.window_review.shutil.which", lambda command: "/usr/bin/tesseract")
    monkeypatch.setattr(shots, "get_frame", lambda *args: Image.new("RGB", (640, 360), "#101827"))
    read = Mock(return_value='"EXTRAORDINARY"')
    monkeypatch.setattr(shots, "frame_text", read)
    selector = SimpleNamespace(titles={})
    assert clean_window(selector, Path("source.mp4"), 2, 4) is False
    calls = read.call_count
    selector._window_review_seconds = 100
    assert clean_window(selector, Path("source.mp4"), 2, 4) is False
    assert clean_window(selector, Path("source.mp4"), 1, 6) is False
    assert read.call_count == calls
    assert selector.window_review["known_card_blocks"] == 1


def test_sparse_graphic_ocr_falls_back_when_paragraph_mode_returns_no_words(monkeypatch):
    from movie_pipeline import window_review
    from PIL import ImageFont
    picture = Image.new("RGB", (960, 540), "#102037")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 96)
    ImageDraw.Draw(picture).text((100, 150), "EXTRAORDINARY", font=font, fill="white")
    monkeypatch.setattr(shots, "frame_text", lambda *args: "")
    monkeypatch.setattr(window_review.shutil, "which", lambda *args: "/usr/bin/tesseract")
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=b"EXTRAORDINARY\n"))
    monkeypatch.setattr(window_review.subprocess, "run", run)
    assert "EXTRAORDINARY" in window_review.scene_text(picture)
    assert run.call_args.args[0][-2:] == ["--psm", "11"]


def test_sparse_graphic_line_detection_separates_lettering_from_stars_and_flare(monkeypatch):
    from movie_pipeline import window_review
    from PIL import ImageFont
    picture = Image.new("RGB", (960, 400), "#102037")
    draw = ImageDraw.Draw(picture)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 75)
    draw.text((155, 65), "EXTRAORDINARY", font=font, fill="white")
    # A full-width light streak and an unrelated lower row defeat whole-frame OCR.
    draw.rectangle((0, 165, 959, 170), fill="#eeeeee")
    draw.text((285, 205), "****", font=font, fill="white")
    lines = list(window_review.sparse_text_lines(picture))
    assert lines
    assert any(line.height < picture.height*.5 and line.width > picture.width*.5 for line in lines)
    monkeypatch.setattr(shots, "frame_text", lambda *args: "")
    monkeypatch.setattr(window_review.shutil, "which", lambda *args: "/usr/bin/tesseract")
    def read(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout=b"" if command[-1] == "11" else b"EXTRAORDINARY")
    monkeypatch.setattr(window_review.subprocess, "run", read)
    assert window_review.scene_text(picture) == "EXTRAORDINARY"


def test_sparse_line_fallback_does_not_invent_text_when_ocr_remains_unavailable(monkeypatch):
    from movie_pipeline import window_review
    monkeypatch.setattr(shots, "frame_text", lambda *args: "")
    monkeypatch.setattr(window_review.shutil, "which", lambda *args: "/usr/bin/tesseract")
    monkeypatch.setattr(window_review.subprocess, "run",
                        Mock(return_value=SimpleNamespace(returncode=1, stdout=b"")))
    assert window_review.scene_text(Image.new("RGB", (960, 400), "#102037")) == ""


def test_preview_card_rejection_can_fall_back_to_a_verified_clean_held_frame():
    source = Path("source.mp4")
    selector = SimpleNamespace(
        card_kind=lambda *args: None,
        relevance=lambda *args: np.array([.8]),
        window_clean=lambda path, start, seconds, **kwargs: bool(kwargs.get("still")),
    )
    result = previews.choose_preview(selector, [source], {str(source): [
        {"start": 4, "end": 12, "motion": 20}]}, "A complete event", 4, True)
    assert result["still"] is True and result["muted"] is True
    assert not result["native_verified"]
    assert result["fallback_reason"] == "no_clean_continuous_preview"
