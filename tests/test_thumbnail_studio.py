import numpy as np
import pytest
from PIL import Image, ImageDraw

import movie_pipeline.thumbnail_studio as studio


def still(color, bars=False):
    image = Image.new("RGB", (1920, 1080), color)
    draw = ImageDraw.Draw(image)
    for i in range(0, 1920, 60):
        draw.line((i, 0, i + 300, 1080), fill=tuple(min(255, c + 60) for c in color), width=12)
    if bars:
        draw.rectangle((0, 0, 1920, 140), fill=(0, 0, 0))
        draw.rectangle((0, 940, 1920, 1080), fill=(0, 0, 0))
    return image


@pytest.fixture
def offline(monkeypatch):
    images = {"/a": still((150, 60, 40), bars=True), "/b": still((40, 90, 150)), "/c": still((60, 140, 70)), "/d": still((140, 130, 40))}
    monkeypatch.setattr(studio, "fetch_still", lambda path, cache: images.get(path))
    monkeypatch.setattr("movie_pipeline.stills_trailer.fetch_original", lambda path, cache: None)
    monkeypatch.setattr(studio, "has_burned_text", lambda image: False)
    monkeypatch.setattr("movie_pipeline.scenes.rate_thumbnail", lambda image, *args, **kw: None)
    monkeypatch.setattr("movie_pipeline.image_discovery.search", lambda film: [])
    def photos(films, work):
        pool=[]
        for index, film in enumerate(films):
            for path in film.get("backdrops", []):
                image=images.get(path)
                if image is not None:
                    candidate=studio.Candidate(image,index,"publicity-fallback",score=1)
                    candidate.notes={"source_kind":"publicity-fallback","url":"https://image.tmdb.org/t/p/original"+path}
                    pool.append(candidate)
        return pool, []
    monkeypatch.setattr("movie_pipeline.image_discovery.gather_photos", photos)


def films(service=None):
    first = {"title": "One", "backdrops": ["/a", "/b"]}
    if service:
        first["watch_availability"] = {"subscription": [service]}
    return [first, {"title": "Two", "backdrops": ["/c"]}, {"title": "Three", "backdrops": ["/d"]}]


def test_letterbox_bars_are_removed():
    trimmed = studio.trim_bars(still((150, 60, 40), bars=True))
    assert trimmed.height < 820 and trimmed.width > 1900
    assert studio.trim_bars(still((150, 60, 40))).size == (1920, 1080)


def test_three_distinct_text_free_thumbnails(offline, tmp_path, monkeypatch):
    monkeypatch.delenv("THUMBNAIL_TEXT", raising=False)
    report = studio.build(films(), [], [], ["Watch these"], tmp_path, tmp_path / "work")
    assert len(report) == 10
    assert report[0]["style"] == "hero"
    assert report[1]["style"] in {"split-2","split-3","face"}
    pixels = [np.asarray(Image.open(tmp_path / f"thumbnail-{i:02}.jpg"), dtype=float) for i in range(1,11)]
    assert all(p.shape == (720, 1280, 3) for p in pixels)
    assert all("service" not in r for r in report)
    assert all(r["style"] == "searched-photo" for r in report[5:])
    assert all(p[3,3,0] > p[3,3,1]*1.5 for p in pixels)
    assert report[-1]["file"] == "thumbnail-10.jpg"


def test_panels_have_white_diagonal_dividers(offline):
    candidates = [studio.Candidate(still(c), i, "x") for i, c in enumerate([(150, 60, 40), (40, 90, 150), (60, 140, 70)])]
    canvas = np.asarray(studio.panels(candidates))
    assert canvas[360, 425:430].min() > 230  # a divider crosses the middle near the first third


def test_service_badge_only_when_number_one_is_listed(offline, tmp_path):
    report = studio.build(films("Paramount+ Amazon Channel"), [], [], ["x"], tmp_path, tmp_path / "work")
    assert all("service" not in r for r in report)
    assert studio.service_on_number_one(films()) is None


def test_grade_keeps_size_and_adds_punch():
    flat = Image.new("RGB", (640, 360), (110, 110, 110))
    ImageDraw.Draw(flat).rectangle((200, 100, 440, 260), fill=(150, 150, 150))
    graded = studio.cinematic_grade(flat)
    assert graded.size == flat.size
    assert studio.phone_check(graded) >= studio.phone_check(flat) * 0.9


def test_genre_comes_from_title_and_tmdb_genres():
    horror = [{"genres": ["Horror", "Mystery"]}, {"genres": ["Horror"]}, {"genres": ["Thriller"]}]
    assert studio.detect_genre(horror, "8 Movies That Will Ruin Your Sleep") == "horror"
    assert studio.detect_genre([{"genres": ["Action"]}] * 3, "Best movies") == "action"
    assert studio.detect_genre([{"genres": ["Drama"]}], "Top 5 scariest films") == "horror"
    assert studio.detect_genre([], "") == studio.DEFAULT_GENRE


def test_horror_grade_is_dark_cold_and_keeps_reds():
    image = Image.new("RGB", (640, 360), (150, 140, 110))
    ImageDraw.Draw(image).rectangle((260, 120, 380, 240), fill=(200, 20, 20))
    horror = np.asarray(studio.genre_grade(image, "horror"), dtype=float)
    action = np.asarray(studio.genre_grade(image, "blockbuster"), dtype=float)
    assert horror.mean() < action.mean() - 10                       # darker
    background = horror[40, 40]
    assert background.max() - background.min() < 40                 # colour drained from the background
    blood = horror[180, 320]
    assert blood[0] > blood[1] + 80 and blood[0] > blood[2] + 80     # reds survive


def test_logo_words_and_corner_bugs_reject_a_frame(monkeypatch):
    image = Image.new("RGB", (1280, 720), (30, 30, 30))
    monkeypatch.setattr("movie_pipeline.shots.frame_text", lambda img: "hulu" if img.size != (1280, 720) else "")
    assert studio.has_burned_text(image)                             # a lone corner logo
    monkeypatch.setattr("movie_pipeline.shots.frame_text", lambda img: "")
    assert not studio.has_burned_text(image)
    monkeypatch.setattr("movie_pipeline.shots.frame_text", lambda img: "Official Trailer" if img.size == (1280, 720) else "")
    assert studio.has_burned_text(image)


def test_scene_descriptions_pick_scary_shots(monkeypatch, tmp_path):
    shots = [{"start": i, "end": i + 1} for i in range(4)]
    descriptions = ["two friends smiling in a sunny park", "a terrified woman screams in a dark hallway",
                    "a man talking calmly at a desk", "a masked figure with a knife in the shadows"]
    monkeypatch.setattr("movie_pipeline.scenes.load", lambda trailer, count: {"descriptions": descriptions, "embeddings": [[0.0]] * 4})
    monkeypatch.setattr("movie_pipeline.scenes.embed", lambda texts: (_ for _ in ()).throw(RuntimeError("offline")))
    ranked = studio.genre_shots(tmp_path / "t.mp4", shots, studio.GENRE_PROFILES["horror"])
    assert {ranked[0][2], ranked[1][2]} == {descriptions[1], descriptions[3]}
    assert ranked[-1][1] == 0.0


def test_vision_logo_flag_excludes_a_candidate(monkeypatch):
    monkeypatch.setenv("SCENE_DESCRIPTIONS", "true")
    candidates = [studio.Candidate(still((80, 80, 80)), 0, "x", score=5), studio.Candidate(still((90, 90, 90)), 0, "y", score=4)]
    verdicts = iter([{"large_face": True, "emotion": 9, "action": 3, "genre_fit": 9, "logo": True, "score": 9},
                     {"large_face": True, "emotion": 8, "action": 3, "genre_fit": 8, "logo": False, "score": 8}])
    monkeypatch.setattr("movie_pipeline.scenes.rate_thumbnail", lambda image, *a, **k: next(verdicts))
    studio.rate_with_vision(candidates, profile=studio.GENRE_PROFILES["horror"])
    assert candidates[0].score < candidates[1].score


def test_service_mark_prefers_a_real_listing():
    listed = films("Shudder Amazon Channel")
    assert studio.choose_service(listed, [1, 2])[0] == "Shudder"
    other = films()
    other[2]["watch_availability"] = {"subscription": ["Hulu"]}
    assert studio.choose_service(other, [1, 2]) == ("Hulu", "listed for Three")
    assert studio.choose_service(films(), [], "seed")[0] in studio.RANDOM_SERVICES


def test_short_phrase_uses_model_phrase_or_title_words():
    assert studio.short_phrase("x", ["Can't Sleep Horror"], "horror") == "Can't Sleep Horror"
    assert studio.short_phrase("Action Movies You Can't Miss", ["one", "a much too long thumbnail phrase here"], "action") == "Action Movies You"


def test_blurry_frames_are_rejected():
    sharp = still((120, 80, 60))
    soft = sharp.filter(__import__("PIL.ImageFilter", fromlist=["x"]).GaussianBlur(12))
    assert studio.frame_sharpness(sharp) > 25 > studio.frame_sharpness(soft)


def test_no_design_repeats_an_image(offline, tmp_path):
    many = {f"/{i}": still((40 + 25 * i, 200 - 20 * i, 60 + 15 * (i % 3))) for i in range(9)}
    for i, image in many.items():
        ImageDraw.Draw(image).ellipse((200 + 90 * int(i[1:]), 200, 700 + 60 * int(i[1:]), 900), fill=(250, 250, 250))
    import movie_pipeline.thumbnail_studio as module
    module.fetch_still = lambda path, cache: many.get(path)
    titles = [{"title": f"T{k}", "backdrops": [f"/{k * 3 + j}" for j in range(3)]} for k in range(3)]
    report = studio.build(titles, [], [], ["Big words"], tmp_path, tmp_path / "work")
    used = [tuple(r["sources"]) + tuple(r["films"]) for r in report]
    assert len(report) == 10
    hashes = [studio._dhash(Image.open(tmp_path / f"thumbnail-0{i}.jpg")) for i in range(1, 6)]
    assert len(set(hashes)) == 5


def test_countdown_design_parts():
    assert studio.count_parts("10 New Shows of 2026 That Are So Freaking Good", ["Freaking Good"], 10, "drama") == \
        ("10", ["FREAKING", "GOOD"], "2026")
    assert studio.count_parts("8 Action Movies of 2026 You Can't Afford to Miss!", ["2026 Action Hits Now"], 8, "action") == \
        ("8", ["MUST", "WATCH"], "2026")
    assert studio.count_parts("Best Horror Movies Ever", [], 7, "horror") == ("7", ["MUST", "WATCH"], "HORROR")
    image = studio.count_headline(Image.new("RGB", (1280, 720), (90, 90, 90)), "10", ["MUST", "WATCH"], "2026")
    assert image.size == (1280, 720)


def test_half_the_designs_get_face_free_text(offline, tmp_path, monkeypatch):
    monkeypatch.delenv("THUMBNAIL_TEXT", raising=False)
    import movie_pipeline.thumbnail_text as text
    monkeypatch.setattr(text, "face_zones", lambda image: [(760, 0, 1280, 720)])  # a face fills the right side
    report = studio.build(films(), [], [], ["Freaking good"], tmp_path, tmp_path / "work", title="Top 3 Insane Prison Escape Movies")
    texted = [r for r in report if r.get("text", {}).get("words")]
    assert [r["file"] for r in texted] == [f"thumbnail-{n:02}.jpg" for n in (1, 3, 5, 7, 9)]
    assert len({r["text"]["words"] for r in texted}) == 5
    assert all(r["text"]["box"][2] <= 760 for r in texted)  # never over the face
    assert texted[0]["text"]["number"] == "3" and texted[0]["text"]["words"] == "FREAKING GOOD"


def test_text_moves_to_the_next_design_when_no_face_free_space(offline, tmp_path, monkeypatch):
    monkeypatch.delenv("THUMBNAIL_TEXT", raising=False)
    import movie_pipeline.thumbnail_text as text
    calls = []
    def zones(image):
        calls.append(1)
        return [(0, 0, 1280, 720)] if len(calls) <= 5 else []  # design 1 is all face (five plans tried)
    monkeypatch.setattr(text, "face_zones", zones)
    report = studio.build(films(), [], [], ["x"], tmp_path, tmp_path / "work", title="Top 10 movies")
    assert report[0]["text"] == {"skipped": "no face-free space"}
    assert [r["file"][10:12] for r in report if r.get("text", {}).get("words")] == ["02", "03", "05", "07", "09"]


def test_text_can_be_turned_off(offline, tmp_path, monkeypatch):
    monkeypatch.setenv("THUMBNAIL_TEXT", "off")
    report = studio.build(films(), [], [], ["x"], tmp_path, tmp_path / "work")
    assert not any("text" in r for r in report)


def test_text_plans_follow_the_reference_style():
    import movie_pipeline.thumbnail_text as text
    plans = text.text_plans("5 Insane Prison Escape Movies", ["Non Stop Fight"], 5, "action")
    assert [p["layout"] for p in plans] == ["line", "band", "accent", "line", "accent"]
    assert plans[0] == {"number": "5", "words": "NON STOP FIGHT", "tag": "", "layout": "line"}
    assert plans[1]["words"] == "INSANE" and plans[1]["tag"] == "PRISON ESCAPE"
    block = text.render_block(plans[1], 100)
    assert block.mode == "RGBA" and block.width > 4 * block.height  # one line, not a stack


def test_text_is_one_line_on_the_bottom_edge_beside_faces():
    import movie_pipeline.thumbnail_text as text
    from PIL import Image
    plan = text.text_plans("Top 10 Insane Movies", ["Freaking good"], 10, "action")[0]
    zones = [(640, 120, 1000, 700)]  # a big face right of centre, down to the bottom
    block, x, y, anchor, unit = text.place(plan, zones)
    assert anchor in {"bottom-left", "bottom-right"}
    assert x + block.width <= 640 or x >= 1000
    letters_bottom = y + block.height - block.info["below"]
    assert 720 - 30 <= letters_bottom <= 720  # sits on the bottom edge
    picture, info = text.apply(Image.new("RGB", (1280, 720), (90, 60, 40)), plan)
    assert info["position"] == "bottom" and info["box"][3] >= 700


def test_the_most_clickable_design_is_chosen_for_upload(offline, tmp_path, monkeypatch):
    import json
    import movie_pipeline.thumbnail_pick as pick
    monkeypatch.delenv("THUMBNAIL_TEXT", raising=False)
    files = {}
    def local(image, entry, chosen):
        files[id(image)] = entry["file"]
        return {"thumbnail-01.jpg": 3.0, "thumbnail-04.jpg": 2.0}.get(entry["file"], 1.0)
    # Locally number one looks best, but the vision model finds design 4 far more clickable.
    monkeypatch.setattr(pick, "local_score", local)
    monkeypatch.setattr(pick, "vision_verdict", lambda image, label, hint: 10.0 if files[id(image)] == "thumbnail-04.jpg" else 1.0)
    report = studio.build(films(), [], [], ["x"], tmp_path, tmp_path / "work", title="Top 3 movies")
    choice = json.loads((tmp_path / "thumbnail-choice.json").read_text())
    assert choice["file"] == "thumbnail-04.jpg" and choice["vision_rated"] == 6
    assert choice["ranking"][1]["file"] == "thumbnail-01.jpg"
    assert all("click_score" in entry for entry in report)


def test_choice_falls_back_to_local_evidence_without_vision(monkeypatch):
    import movie_pipeline.thumbnail_pick as pick
    from PIL import Image
    from movie_pipeline import scenes
    monkeypatch.setattr(scenes, "enabled", lambda: False)
    flat, busy = Image.new("RGB", (1280, 720), (60, 60, 60)), Image.effect_noise((1280, 720), 90).convert("RGB")
    report = [{"file": "thumbnail-01.jpg", "style": "hero"}, {"file": "thumbnail-02.jpg", "style": "split",
              "text": {"words": "INSANE"}}, {"file": "thumbnail-03.jpg", "style": "typographic-fallback"}]
    choice = pick.choose([flat, busy, busy], report, [[], [], []])
    assert choice["file"] == "thumbnail-02.jpg" and choice["vision_rated"] == 0
    assert choice["ranking"][-1]["file"] == "thumbnail-03.jpg"
