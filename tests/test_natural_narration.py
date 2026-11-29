"""Requested editorial changes: meaning-led writing and natural measured timing."""
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from movie_pipeline import cta
from movie_pipeline.script import Writer, OPENING, CLOSING, narration_material, plain_words
from movie_pipeline.sound_design import delivery_speed
from movie_pipeline.voice import thought_pause


def test_normalization_preserves_creative_words_and_titles():
    text = "Compelling evidence makes Significant Other unsettling."
    assert plain_words(text, protected=["Significant Other"]) == text


def test_story_material_is_distinct_from_metadata():
    facts = {"title": "Example", "overview": "Two friends lose their car.",
             "tagline": "A significant event.", "tmdb_rating": 8.1, "tmdb_votes": 20,
             "wiki_reception": "Remarkable chemistry.", "cast": ["An Actor as Sam"]}
    material = narration_material(facts)
    assert material == {"title": "Example", "overview": facts["overview"]}
    assert facts["cast"] == ["An Actor as Sam"]
    assert facts["tagline"] == "A significant event."


def test_general_editor_can_shorten_far_beyond_old_percentage():
    writer = Writer()
    short = "Number 1: Example. Two friends lose their car."
    writer.ask = Mock(return_value={"paragraphs": [{"text": short, "delivery": "normal"}]})
    draft = ["Number 1: Example. "+"This offers a significant portrayal of remarkable themes. "*20]
    result, labels = writer.edit("Top movies", "Casual", "review", {"title": "Example"}, draft, rank=1)
    assert result == [short] and labels == ["normal"]
    assert len(short.split()) < len(draft[0].split())*.3
    prompt = writer.ask.call_args.args[0]
    assert "not a retention percentage" in prompt
    assert "Preserve distinct useful story" in prompt and "Do not pad to a word count" in prompt
    assert "partial cast/character list" in prompt  # source guidance, not a rejection gate


def test_figures_names_and_plot_endings_are_not_factual_or_spoiler_gated():
    writer = Writer()
    draft = "Number 1: Example. In 2099, Ada finds the missing car and wins."
    writer.ask = Mock(return_value={"paragraphs": [draft]})
    assert writer.narration("Top movies", "Tell the story", "rank 1", {"title": "Example"}, 100) == [draft]
    assert writer.ask.call_count == 1
    prompt = writer.ask.call_args.args[0].casefold()
    assert "spoiler boundary" in prompt  # guidance may vary; the supplied complete take still passes


def test_narration_uses_flexible_story_guidance_instead_of_rotating_templates():
    prompts = []
    writer = Writer()
    def ask(prompt, schema, **kwargs):
        prompts.append(prompt)
        return {"paragraphs": ["Number 1: Example. Two friends lose their car."]}
    writer.ask = ask
    writer.narration("Top movies", "Casual", "rank 1", {"title": "Example", "tagline": "MAGIC PHRASE"}, None)
    assert "Automatic length" in prompts[0]
    assert "MAGIC PHRASE" not in prompts[0]
    assert "Structure, in this order" not in prompts[0]
    assert "Choose the opening and order" in prompts[0]


@pytest.mark.parametrize("automatic", [True, False])
def test_auto_and_selected_minutes_supply_soft_review_guidance_without_padding(automatic):
    writer = Writer()
    writer.plan = lambda *args: {}
    targets = []
    short = "Number 1: Example. Two friends lose their car."
    def narration(topic, brief, label, facts, target):
        targets.append(target)
        return [short]
    writer.narration = narration
    writer.edit = lambda topic, brief, role, facts, paragraphs, **kwargs: (paragraphs, ["normal"])
    films = [{"title": "Example", "year": 2025},
             *[{"title": f"Other {i}", "year": 2025} for i in range(4)]]
    result = writer.write("Top 5", "Casual", films,
                          target_seconds=300, only={"film-0"}, automatic=automatic)
    assert len(targets) == 1 and targets[0] > len(short.split())
    section = result["sections"][0]
    assert section["automatic_runtime"] is automatic
    assert section["planning_words"] == targets[0]
    # The planning amount does not reject or pad a complete, much shorter review.
    assert section["paragraphs"] == [short]


@pytest.mark.parametrize("target", [25, 100, 240])
def test_narration_accepts_complete_story_below_soft_planning_guidance(target):
    writer = Writer()
    short = "Number 1: Example. Two friends lose their car."
    writer.ask = Mock(return_value={"paragraphs": [short]})
    assert writer.narration("Top movies", "Casual", "rank 1", {"title": "Example"}, target) == [short]
    assert writer.ask.call_count == 1
    prompt = writer.ask.call_args.args[0]
    assert f"About {target} words is loose planning guidance, never a minimum." in prompt
    assert "Do not pad short material." in prompt


@pytest.mark.parametrize("seconds,expected", [(12, 1.0), (18, 1.18), (7, .9)])
def test_recorded_pace_controls_adjustment_without_blind_multiplier(seconds, expected):
    assert delivery_speed(1.0, "normal", words=30, seconds=seconds) == expected


def test_already_fast_action_take_is_not_accelerated_again():
    assert delivery_speed(1.08, "hype", words=40, seconds=11) <= 1
    assert delivery_speed(1.08, "hype", words=30, seconds=11) == 1


def test_short_movie_announcements_preserve_articulation():
    assert delivery_speed(1.08, "hype", words=6, seconds=3) == 1


def test_phrase_pause_accounts_for_existing_boundary_silence_without_cutting_audio():
    rate = 1000
    voiced = np.ones(1000)*.1
    previous = np.r_[voiced, np.zeros(200)]
    following = np.r_[np.zeros(200), voiced]
    before = previous.copy(), following.copy()
    assert thought_pause(previous, following, rate, "One complete thought.") == 0
    assert .1 <= thought_pause(voiced, voiced, rate, "One complete thought.") <= .28
    assert np.array_equal(previous, before[0]) and np.array_equal(following, before[1])


def test_pause_follows_actual_phrase_duration():
    fast = np.ones(1000)*.1
    slow = np.ones(3000)*.1
    assert thought_pause(fast, fast, 1000, "One two three four five six.") < thought_pause(
        slow, fast, 1000, "One two three four five six.")


def test_bundled_subscribe_choices_are_more_than_three_reactions_and_eight_jokes(tmp_path):
    assert len(cta.REACTIONS) >= 9
    assert len({joke for reaction in cta.REACTIONS for joke in reaction["jokes"]}) >= 50
    for reaction in cta.REACTIONS:
        path = cta._asset(reaction, tmp_path)
        assert path.exists()
    assert len({cta._preferred("Movies", "Casual", str(i)) for i in range(100)}) > 3


def test_episode_specific_subscribe_line_is_used_before_backup_jokes(tmp_path):
    suggestion = {"theme": "approval", "text": "Like and subscribe. Keanu agrees that movie night needs better choices."}
    plan = cta.prepare_cta("Comedies", "Casual", "seed", tmp_path, suggestion=suggestion)
    assert plan["theme"] == "approval" and plan["text"] == suggestion["text"]
    assert cta.cta_variants(plan)[0] == plan
    assert len(cta.cta_variants(plan)) == 3


def test_invalid_optional_subscribe_suggestion_uses_a_complete_local_pair(tmp_path):
    plan = cta.prepare_cta("Movies", "", "seed", tmp_path,
                          suggestion={"theme": "missing", "text": "Something unrelated."})
    reaction = next(row for row in cta.REACTIONS if row["theme"] == plan["theme"])
    assert plan["text"] in reaction["jokes"]
    assert plan["path"]


def test_end_screen_shortens_without_changing_final_hold():
    from inspect import signature
    from movie_pipeline.cli import END_SCREEN_SECONDS
    from movie_pipeline.render import finish
    assert END_SCREEN_SECONDS == 10
    assert signature(finish).parameters["ending_hold"].default == 3



@pytest.mark.parametrize("saved_guidance,expected", [(None, 25), (180, 180)])
def test_stale_auto_checkpoint_migrates_with_soft_planning_and_no_padding(saved_guidance, expected):
    writer = Writer()
    short = "Number 1: Example. Two friends lose their car."
    writer.narration = Mock(return_value=[short])
    writer.edit = lambda *args, **kwargs: (args[4], ["normal"])
    draft = {"sections": [{"kind": "film", "film": 0, "paragraphs": ["Old review."]}],
             "package": {"script_policy_version": 1}}
    if saved_guidance is not None:
        draft["sections"][0]["planning_words"] = saved_guidance
    result = writer.refresh_editorial("Top movies", "Casual",
                                      [{"title": "Example", "year": 2025}], draft, automatic=True)
    section = result["sections"][0]
    assert section["automatic_runtime"] is True
    assert writer.narration.call_args.args[4] == expected
    assert len(short.split()) < expected and section["paragraphs"] == [short]
    assert "automatic_runtime" not in draft["sections"][0]
    assert draft["sections"][0]["paragraphs"] == ["Old review."]
    assert draft["package"]["script_policy_version"] == 1


def test_exceptionally_long_sentence_is_bounded_without_losing_words():
    from movie_pipeline.voice import phrases
    text = " ".join(f"word{i}" for i in range(245))+"."
    chunks = phrases([text])
    assert all(len(chunk.split()) <= 90 for chunk in chunks)
    assert " ".join(chunks) == text


def test_exceptionally_long_sentence_prefers_existing_clause_boundaries():
    from movie_pipeline.voice import phrases
    clause = " ".join(["one"]*50)+","
    text = clause+" "+" ".join(["two"]*50)+"."
    assert phrases([text]) == [clause, " ".join(["two"]*50)+"."]
