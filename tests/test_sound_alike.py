from movie_pipeline.voice import speech_check


def test_sound_alike_names_pass_the_speech_check():
    assert speech_check("Number 5: Dredd.", [{"start": 0, "end": 2, "text": "number five dread"}])["accepted"]
    assert speech_check("Number 4: Carrie.", [{"start": 0, "end": 2, "text": "Number four, carry."}])["accepted"]
    assert not speech_check("Number 5: Dredd.", [{"start": 0, "end": 2, "text": "number five bread"}])["accepted"]
    assert not speech_check("Number 4: Carrie.", [{"start": 0, "end": 2, "text": "number four, cat"}])["accepted"]


def test_voicing_confusions_pass_but_other_words_do_not():
    assert speech_check("Number 4: Bandidos.", [{"start": 0, "end": 2, "text": "Number four, Banditos."}])["accepted"]
    assert not speech_check("Number 4: Bandidos.", [{"start": 0, "end": 2, "text": "Number four, bananas."}])["accepted"]


import pytest


@pytest.mark.parametrize("expected,heard", [
    ("Number 10: Maid.", "Number ten, made."),
    ("Number 8: Mare of Easttown.", "Number eight, Mayor of Easttown."),
    ("Number 8: Mare of Easttown.", "No. 8, Mayor of Easttown."),
    ("Number 8: Mare of Easttown.", "8. Mayor of Easttown"),
    ("Number 2: Heir.", "Number two, air."),
    ("Number 3: Plane.", "Number three, plain."),
    ("Number 4: Sole.", "Number four, soul."),
    ("Number 1: Night.", "Number one, knight."),
    ("Number 6: The Payer.", "Number six, the pair."),
    ("Number 7: Layer.", "Number seven, lair."),
])
def test_dictionary_homophones_keep_complete_rank_announcements(expected, heard):
    result = speech_check(expected, [{"start": 0, "end": 2.8, "text": heard}])
    assert result["accepted"], result
    assert result["coverage"] == result["precision"] == 1
    assert result["heard"] == heard


@pytest.mark.parametrize("heard", [
    "Number eleven, made.",
    "Number ten.",
    "Made.",
    "Number ten, mad.",
    "Number ten, mate.",
    "Number ten, meet.",
    "Number ten, made up.",
    "Number ten, made. Number ten, made.",
])
def test_homophones_do_not_hide_wrong_rank_missing_title_or_extra_speech(heard):
    assert not speech_check("Number 10: Maid.", [{"start": 0, "end": 3, "text": heard}])["accepted"]


@pytest.mark.parametrize("heard", [
    "No. 7, Mayor of Easttown.",
    "Number eight, more of Easttown.",
    "Number eight, Mayor of East Elm.",
    "Number eight, Mayor of.",
    "Mayor of Easttown.",
])
def test_multiword_title_still_requires_every_word_and_correct_rank(heard):
    assert not speech_check("Number 8: Mare of Easttown.", [{"start": 0, "end": 3, "text": heard}])["accepted"]


def test_dictionary_route_is_bounded_and_preserves_different_vowels():
    from movie_pipeline.homophones import pronunciation_forms
    assert pronunciation_forms("maid") & pronunciation_forms("made")
    assert pronunciation_forms("mare") & pronunciation_forms("mayor")
    assert not pronunciation_forms("maid") & pronunciation_forms("mad")
    assert not pronunciation_forms("maid") & pronunciation_forms("mate")
    assert not pronunciation_forms("10")
    assert not pronunciation_forms("x" * 65)


def test_pronunciation_matching_is_only_enabled_for_standalone_rank_titles():
    from movie_pipeline.voice import _aligned_tokens
    assert _aligned_tokens(["maid"], ["made"]) == (set(), set())
    assert _aligned_tokens(["maid"], ["made"], allow_homophones=True) == ({0}, {0})


def test_homophone_verified_initial_audio_is_retained_without_new_tts(monkeypatch, tmp_path):
    from unittest.mock import Mock
    from movie_pipeline import speech_recovery

    audio = tmp_path / "initial.wav"
    audio.write_bytes(b"unchanged-test-audio")
    monkeypatch.setattr(speech_recovery, "duration", lambda _: 2.5)
    monkeypatch.setattr(speech_recovery.voice, "captions",
                        lambda *args, **kwargs: [{"start": 0, "end": 2.5, "text": "Number ten, made."}])
    factory = Mock(side_effect=AssertionError("Verified speech must not be regenerated"))
    service = speech_recovery.SpeechRecovery(object(), factory, tmp_path / "checks")
    retained, cues = service.recover("Number 10: Maid.", audio, allow_split=False)
    assert retained == audio
    assert retained.read_bytes() == b"unchanged-test-audio"
    assert cues[0]["text"] == "Number ten, made."
    factory.assert_not_called()
    assert service.events[-1]["accepted"]


@pytest.mark.parametrize("expected,heard", [
    ("Number 10: Maid.", "ten made"),
    ("Number 8: Mare of Easttown.", "eight, Mayor of Easttown"),
    ("Number 2: Heir.", "two air"),
    ("Number 3: Plane.", "three plain"),
    ("Number 1: M3GAN.", "one Megan"),
])
def test_verified_rank_subtitles_keep_script_spelling_and_recognized_timing(expected, heard):
    from movie_pipeline.subtitles import script_cues
    recognized = [{"start": 0.25, "end": 2.75, "text": heard}]
    assert speech_check(expected, recognized)["accepted"]
    rebuilt = script_cues(expected, recognized)
    assert " ".join(cue["text"] for cue in rebuilt) == expected
    assert rebuilt[0]["start"] == 0.25
    assert rebuilt[-1]["end"] == 2.75
    assert all(cue["end"] > cue["start"] for cue in rebuilt)


def test_subtitle_fallback_does_not_force_an_unverified_rank_title():
    from movie_pipeline.subtitles import script_cues
    recognized = [{"start": 0, "end": 2, "text": "eleven bread"}]
    assert not speech_check("Number 10: Maid.", recognized)["accepted"]
    assert script_cues("Number 10: Maid.", recognized) == recognized
