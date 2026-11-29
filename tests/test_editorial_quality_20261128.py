"""Regression tests for observed editorial defects; no live services/models."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock
import json
import numpy as np
import pytest
from PIL import Image, ImageDraw

from movie_pipeline.editorial_quality import (
    source_evidence, select_opening, thought_paragraphs, edit_episode, genre_for_film,
    write_editorial_report,
)
from movie_pipeline.intensity import intensity_query, normalize_genre
from movie_pipeline.thumbnail_checks import normalize_photo, blank_patch_fraction


def row(source, start, seconds, strength=.3, intensity=.8):
    return {"source":source,"start":start,"duration":seconds,"score":.8,
            "semantic_strength":strength,"intensity":intensity,"muted":False}


def test_intro_uses_three_films_and_keeps_complete_windows():
    options = {i:[row(f"film{i}",i*10,4+i)] for i in range(3)}
    seen = []
    selected, report = select_opening(options,lambda c:dict(c),lambda c:True)
    assert len({c["film_index"] for c in selected}) == 3
    assert sorted(c["duration"] for c in selected) == [4,5,6]
    assert report["attempted_windows"] == 3
    assert not report["limited_footage"]
    assert all(c.get("transition_in",{}).get("kind","motivated_cut")=="motivated_cut" for c in selected)


def test_intro_works_with_two_or_one_usable_titles_without_quotas():
    options={0:[row("a",1,4)],1:[row("b",2,4)],2:[row("bad",3,4)]}
    selected,report=select_opening(options,lambda c:dict(c),lambda c:c["source"]!="bad")
    assert len(selected)==2 and not report["limited_footage"]
    selected,report=select_opening({0:options[0]},lambda c:dict(c),lambda c:True)
    assert len(selected)==1 and report["limited_footage"]


def test_intro_audio_failure_keeps_clean_visual_but_never_unverified_dialogue():
    selected,_=select_opening({0:[row("a",2,5)],1:[row("b",3,4)]},
                             lambda c:None,lambda c:True)
    assert len(selected)==2
    assert all(c["muted"] and not c["native_verified"] and c["cues"]==[] for c in selected)


def test_intro_does_not_chop_a_long_utterance_to_meet_budget():
    options={0:[row("a",1,6),row("a",10,4)],1:[row("b",1,4)]}
    selected,_=select_opening(options,
        lambda c:{**c,"duration":18} if c["start"]==1 and c["source"]=="a" else dict(c),
        lambda c:True)
    assert {c["source"] for c in selected}=={"a","b"}
    assert next(c for c in selected if c["source"]=="a")["start"]==10


def test_genre_queries_include_scifi_spectacle_without_global_action_bias():
    assert normalize_genre("scifi")=="science fiction"
    assert "landing" in intensity_query("scifi") and "taking off" in intensity_query("sci-fi")
    assert "argument" in intensity_query("drama") and "explosion" not in intensity_query("drama")
    assert genre_for_film({"genres":["Drama"]},"action")=="drama"


def test_evidence_does_not_certify_a_plan_or_partial_cast_as_complete_crew():
    facts={"title":"Border Shift","overview":"Seven engineers cross a closed border.",
           "characters":["Mara","Ivo"],"episode_plan":{"crew":"two engineers"},
           "available_scenes":["Two people talk."]}
    evidence=source_evidence(facts)
    assert evidence["source_story"]=={"overview":facts["overview"]}
    assert evidence["partial_character_names"]==["Mara","Ivo"]
    assert "episode_plan" not in evidence["source_story"]


def test_episode_revision_can_correct_a_fact_without_title_specific_substitutions(tmp_path):
    film={"title":"Border Shift","year":2025,"overview":"Seven engineers cross a closed border."}
    sections=[{"kind":"film","film":0,"paragraphs":["Number 1: Border Shift.","Two engineers cross a border."]}]
    before=deepcopy(sections)
    writer=Mock(model="test",cache_dir=tmp_path)
    writer.ask.return_value={"edits":[{"id":0,"paragraphs":["Number 1: Border Shift.",
                                                        "Seven engineers cross a closed border."]}]}
    result=edit_episode(writer,"One thriller","Keep the ending hidden",sections,[film])
    assert result[0]["paragraphs"][1].startswith("Seven")
    assert sections==before and writer.ask.call_count==1
    prompt=writer.ask.call_args.args[0]
    assert "partial" in prompt and "Source evidence" in prompt and "spoiler boundary" in prompt


@pytest.mark.parametrize("data",[{"edits":[{"id":0,"paragraphs":["Number 2: Wrong.","Changed."]}]},
                                 {"edits":[{"id":0,"paragraphs":["Number 1: A."]}]},
                                 {"edits":[{"id":99,"paragraphs":["Changed."]}]}])
def test_bad_episode_edit_retains_complete_script(data):
    writer=Mock(model="test",cache_dir=None)
    writer.ask.return_value=data
    sections=[{"kind":"film","film":0,"paragraphs":["Number 1: A.","The mechanic shelters a family."]}]
    assert edit_episode(writer,"One film","",sections,[{"title":"A"}])==sections


def test_paragraph_pauses_preserve_every_word():
    text=" ".join(["The mechanic takes the family into the workshop because the bridge is closed."]*7)
    pieces=thought_paragraphs([text])
    assert len(pieces)>1
    assert " ".join(pieces)==text


def test_transparent_art_is_not_silently_flattened_into_a_photo():
    assert normalize_photo(Image.new("RGBA",(100,80),(255,255,255,0))) is None
    photo=normalize_photo(Image.new("RGBA",(100,80),(20,30,40,255)))
    assert photo.mode=="RGB" and photo.getpixel((5,5))==(20,30,40)


def test_large_blank_white_block_is_scored_as_a_composition_problem():
    image=Image.new("RGB",(1280,720),"#24314e")
    ImageDraw.Draw(image).rectangle((400,420,1000,719),fill="white")
    assert blank_patch_fraction(image)>.1
    assert blank_patch_fraction(Image.new("RGB",(1280,720),"#24314e"))==0


def test_motion_recovery_displaces_high_resolution_stills_but_not_foreign_title(monkeypatch,tmp_path):
    from movie_pipeline import source_pool, video_settings
    still=tmp_path/"movie-12-2160p.mp4"
    motion=tmp_path/"movie-12-2160p-extra.mp4"
    wrong=tmp_path/"movie-99-2160p-extra.mp4"
    for path in (still,motion,wrong):
        path.write_bytes(b"fixture")
    still.with_suffix(".json").write_text(json.dumps({"stills_fallback":True}))
    monkeypatch.setattr(video_settings,"source_detail",lambda p:{"detail_height":2160 if p==still else 1080})
    result=source_pool.promote_source_pool([still,motion,wrong])
    assert result[0]==motion and wrong not in result and still in result


def test_audio_handles_need_explicit_verified_bounds(monkeypatch):
    from movie_pipeline import render
    monkeypatch.setattr(render,"probe",Mock(side_effect=AssertionError("unverified audio must not be read")))
    assert render.j_cut(Path("a"),Path("b"),5) is False
    assert render.l_cut(Path("a"),Path("b"),5) is False


def test_actual_output_report_records_opening_diversity_and_final_script(tmp_path):
    output=tmp_path/"out";output.mkdir()
    timeline=[{"start":2,"duration":4,"type":"cold-open","film":"A","shots":[row("a",1,4)]},
              {"start":6,"duration":4,"type":"cold-open","film":"B","shots":[row("b",1,4)]}]
    write_editorial_report(output,tmp_path,[{"title":"A"},{"title":"B"}],
                           {"sections":[{"paragraphs":["The final spoken text."]}]},timeline)
    report=json.loads((output/"editorial-quality-report.json").read_text())
    assert report["opening_distinct_titles"]==2 and report["advisories"]==[]
    assert (output/"final-script.txt").read_text().strip()=="The final spoken text."


def test_stills_recovery_does_not_repeat_discovery_in_every_extra_round(monkeypatch,tmp_path):
    from movie_pipeline import secondary_footage
    primary=tmp_path/"movie-12-2160p.mp4"
    primary.write_bytes(b"fixture")
    primary.with_suffix(".json").write_text(json.dumps({"stills_fallback":True,"source":"verified title stills"}))
    calls=[]
    monkeypatch.setattr(secondary_footage,"fair_candidates",lambda *a,**k:calls.append(k) or [])
    monkeypatch.setattr(secondary_footage,"require_disk",lambda *a,**k:None)
    monkeypatch.setattr(secondary_footage.download_access,"routes",lambda:["direct"])
    assert secondary_footage.download_secondary({"title":"A"},tmp_path,primary,(3840,2160),slot=3) is None
    assert calls==[]
    assert secondary_footage.download_secondary({"title":"A"},tmp_path,primary,(3840,2160),slot=2) is None
    assert len(calls)==1


def test_episode_can_repair_a_review_that_combined_the_announcement_and_body():
    writer=Mock(model="test",cache_dir=None)
    writer.ask.return_value={"edits":[{"id":0,"paragraphs":["Number 1: Border Shift.",
                        "Seven engineers cross a closed border."]}]}
    sections=[{"kind":"film","film":0,"paragraphs":["Number 1: Border Shift. Two engineers cross a border."]}]
    result=edit_episode(writer,"One film","",sections,[{"title":"Border Shift","overview":"Seven engineers cross a closed border."}])
    assert result[0]["paragraphs"]==writer.ask.return_value["edits"][0]["paragraphs"]


def test_peak_preview_is_not_displaced_by_a_fresh_but_idle_shot():
    from movie_pipeline.previews import choose_preview
    class Selector:
        def card_kind(self,*args): return None
        def relevance(self,path,text):
            if "quiet static" in text: return np.array([.1,.8])
            if "People fighting" in text: return np.array([.8,.1])
            return np.array([.2,.8])
        def freshness(self,path,start,seconds): return 0 if start<20 else 1
        visual_freshness=freshness
        def unused_windows(self,path,start,end): return [(start,end)]
    source=Path("action.mp4")
    shots=[{"start":10,"end":18,"motion":10},{"start":40,"end":48,"motion":40}]
    clip=choose_preview(Selector(),[source],{str(source):shots},"An action heist",3.5,True,{str(source):[]},genre="action")
    # Either the exact scene boundary or a small safety inset is valid.
    # The important result is the action scene, not the fresh idle shot at 40s.
    assert 10 <= clip["start"] < 18
    assert clip["duration"] == pytest.approx(3.5)
    assert clip["start"]+clip["duration"]<=18


def test_known_promotional_cards_never_return_as_exhausted_source_footage():
    from movie_pipeline.previews import choose_preview
    from movie_pipeline.core import PipelineError
    selector=Mock()
    selector.card_kind.return_value="promo"
    selector.relevance.return_value=np.zeros(1)
    source=Path("promo-only.mp4")
    with pytest.raises(PipelineError,match="only detected promotional"):
        choose_preview(selector,[source],{str(source):[{"start":0,"end":10,"motion":0}]},
                       "One film",4,False)


def test_group_crop_keeps_two_faces_and_memoizes_detection(monkeypatch):
    from movie_pipeline.thumbnail_checks import group_safe_crop
    from movie_pipeline.thumbnail_studio import Candidate
    import movie_pipeline.thumbnail_studio as studio
    image=Image.new("RGB",(600,900),"#15253a")
    draw=ImageDraw.Draw(image)
    draw.rectangle((100,50,200,150),fill="red")
    draw.rectangle((100,750,200,850),fill="blue")
    candidate=Candidate(image,0,"publicity-fallback")
    candidate.face=(100,50,100,100)
    detect=Mock(return_value=[(100,50,100,100),(100,750,100,100)])
    monkeypatch.setattr(studio,"detect_faces",detect)
    for _ in range(2):
        crop=group_safe_crop(candidate,1280,720,lambda:pytest.fail("must protect both faces"))
        assert crop.size==(1280,720)
        assert crop.getpixel((520,80))[0]>200
        assert crop.getpixel((520,640))[2]>200
    assert detect.call_count==1


@pytest.mark.parametrize("text",["AND CURTIS '50 CENT' JACKSON","THE DIRECTOR OF SNATCH"])
def test_promotional_credit_lines_are_not_mistaken_for_story_images(text):
    from movie_pipeline.shots import text_card_kind
    assert text_card_kind(text)=="promo"


def test_same_detected_face_is_not_treated_as_two_people(monkeypatch):
    from movie_pipeline.thumbnail_checks import group_safe_crop
    from movie_pipeline.thumbnail_studio import Candidate
    import movie_pipeline.thumbnail_studio as studio
    candidate=Candidate(Image.new("RGB",(600,400),"#24314e"),0,"publicity-fallback")
    candidate.face=(100,100,100,100)
    monkeypatch.setattr(studio,"detect_faces",lambda image:[(102,100,100,100)])
    fallback=Mock(return_value=Image.new("RGB",(1280,720),"blue"))
    result=group_safe_crop(candidate,1280,720,fallback)
    fallback.assert_called_once()
    assert result.getpixel((20,20))==(0,0,255)


def test_opening_matches_the_exit_and_entry_energy_of_complete_clips():
    a={**row("a",0,5,intensity=.95),"entry_energy":.9,"exit_energy":.3}
    b={**row("b",0,5,intensity=.8),"entry_energy":.3,"exit_energy":.8}
    c={**row("c",0,5,intensity=.7),"entry_energy":.8,"exit_energy":.6}
    clips,_=select_opening({0:[a],1:[c],2:[b]},lambda x:dict(x),lambda x:True)
    assert [clip["source"] for clip in clips]==["a","b","c"]
    assert sorted(clip["duration"] for clip in clips)==[5,5,5]


def test_failed_promoted_source_falls_back_without_crossing_movie_identity():
    from movie_pipeline import source_pool
    helper=getattr(source_pool,"fallback_pool_inputs",None)
    if helper is None:
        from movie_pipeline.production_quality import fallback_pool_inputs as helper
    original=Path("movie-12-1080p.mp4")
    promoted=Path("movie-12-2160p-extra.mp4")
    other=Path("movie-99-2160p.mp4")
    pools=[[promoted,original],[other]]
    trailers=[promoted,other]
    lookup={str(original):[{"start":10,"end":20}],str(promoted):[{"start":40,"end":50}],
            str(other):[{"start":60,"end":70}]}
    shots=[lookup[str(promoted)],lookup[str(other)]]
    assert helper(pools,trailers,shots,lookup,[original,other],{str(promoted)},affected_films={0})
    assert trailers==[original,other]
    assert pools==[[original],[other]] and shots[0]==lookup[str(original)]


def test_episode_wording_changes_preserve_existing_expressive_delivery():
    writer=Mock(model="test",cache_dir=None)
    writer.ask.return_value={"edits":[{"id":0,"paragraphs":["Number 1: Border Shift.",
                                        "Seven engineers try to cross the closed border."]}]}
    original=[{"kind":"film","film":0,"paragraphs":["Number 1: Border Shift.",
                                                  "Two engineers cross the border."],
               "delivery":["hype","dramatic"]}]
    result=edit_episode(writer,"One thriller","",original,
                        [{"title":"Border Shift","overview":"Seven engineers cross a closed border."}])
    assert result[0]["delivery"]==["hype","dramatic"]
