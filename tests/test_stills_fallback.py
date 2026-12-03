import json

import pytest
from PIL import Image, ImageDraw

from movie_pipeline import footage, stills_trailer
from movie_pipeline.core import PipelineError, duration, probe

FILM = {"title": "Blocked Film", "year": 2022, "kind": "movie", "id": 7, "trailers": [{"key": "abcdefghijk", "site": "YouTube"}],
        "backdrops": [f"/b{i}.jpg" for i in range(6)]}


def picture(index):
    image = Image.new("RGB", (1920, 1080), (40 + index * 30, 60, 90))
    ImageDraw.Draw(image).ellipse((600, 300, 1300, 800), fill=(200, 180 - index * 10, 40))
    return image


def test_stills_trailer_renders_a_usable_clip(monkeypatch, tmp_path):
    monkeypatch.setenv("VIDEO_RESOLUTION", "720")
    monkeypatch.setattr(stills_trailer, "fetch_original", lambda path, cache: picture(int(path[2])))
    path = stills_trailer.build(FILM, tmp_path / "movie-7-720p.mp4", tmp_path)
    assert 35 <= duration(path) <= 37
    streams = {s["codec_type"]: s for s in probe(path)["streams"]}
    assert streams["video"]["height"] == 720 and "audio" in streams
    assert json.loads(path.with_suffix(".json").read_text())["stills_fallback"] is True


def test_too_few_images_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(stills_trailer, "fetch_original", lambda path, cache: None)
    with pytest.raises(PipelineError, match="usable TMDB images"):
        stills_trailer.build(FILM, tmp_path / "x.mp4", tmp_path)


def test_download_uses_stills_only_after_every_route_fails(monkeypatch, tmp_path):
    routes = []
    shared_states = []

    def failing(film, root, path, height, options, yt_dlp, *, state):
        shared_states.append(state)
        routes.append(options.get("proxy", "direct"))
        raise PipelineError("No usable trailer for Blocked Film (2022).")
    monkeypatch.setattr(footage, "_download_route", failing)
    monkeypatch.setattr(footage.download_access, "routes", lambda: ["direct", "fallback"])
    monkeypatch.setattr(footage.download_access, "options", lambda base, route: {"proxy": route})
    built = []
    monkeypatch.setattr(stills_trailer, "build", lambda film, path, root: built.append(path) or path)
    import sys
    import types
    monkeypatch.setitem(sys.modules, "yt_dlp", types.ModuleType("yt_dlp"))
    result = footage.download(FILM, tmp_path)
    assert routes == ["direct", "fallback"] and built == [result]
    assert shared_states[0] is shared_states[1]  # every route shares the same bounded attempt budget
    monkeypatch.setenv("STILLS_FALLBACK", "false")
    with pytest.raises(PipelineError, match="No usable trailer"):
        footage.download(FILM, tmp_path)


from types import SimpleNamespace


TV_FILM = {
    "title": "Verified Show", "year": 2023, "kind": "tv", "id": 7,
    "source": "https://www.themoviedb.org/tv/7", "backdrops": ["/b0.jpg"],
}


def episode(number, *, show=7, season=1, path=None):
    return {"episode_number": number, "season_number": season, "show_id": show,
            "still_path": path or f"/e{number}.jpg"}


def test_sparse_backdrops_are_enriched_with_verified_episode_stills(monkeypatch, tmp_path):
    monkeypatch.setenv("VIDEO_RESOLUTION", "320x180")
    monkeypatch.setenv("TMDB_READ_TOKEN", "private-test-token")
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        assert url == "https://api.themoviedb.org/3/tv/7/season/1"
        return SimpleNamespace(status_code=200, json=lambda: {
            "season_number": 1, "episodes": [episode(i) for i in range(1, 6)]})
    monkeypatch.setattr(stills_trailer.requests, "get", get)
    monkeypatch.setattr(stills_trailer, "fetch_original", lambda path, cache: picture(int(path[2])))
    path = stills_trailer.build(TV_FILM, tmp_path / "fallback.mp4", tmp_path)
    record = json.loads(path.with_suffix(".json").read_text())
    assert 29 <= duration(path) <= 31
    assert record["images"] == 5 and record["episode_images"] == 4
    assert len({row["pixel_sha256"] for row in record["image_provenance"]}) == 5
    assert record["source_width"] == 1920 and record["source_height"] == 1080
    assert record["render_width"] == 320 and record["render_height"] == 180
    assert all(row["production_id"] == 7 for row in record["image_provenance"])
    assert len(calls) == 1
    assert calls[0][1]["headers"] == {"Authorization": "Bearer private-test-token"}
    assert calls[0][1]["allow_redirects"] is False
    assert not any("private-test-token" in str(value) for value in record.values())


def test_episode_gallery_respects_explicit_season_and_verified_gemini_media_id(monkeypatch):
    monkeypatch.setenv("TMDB_READ_TOKEN", "test")
    film = {**TV_FILM, "id": "gemini-public-source", "tmdb_id": 7,
            "source": "https://en.wikipedia.org/wiki/Verified_Show",
            "tmdb_source": "https://www.themoviedb.org/tv/7", "requested_season": 2}
    urls = []
    def get(url, **kwargs):
        urls.append(url)
        return SimpleNamespace(status_code=200, json=lambda: {
            "season_number": 2, "episodes": [
                episode(1, season=2), episode(2, show=999, season=2),
                episode(3, season=1), episode(4, season=2, path="https://example.com/wrong.jpg"),
                episode(5, season=2, path="/../wrong.jpg"),
            ]})
    monkeypatch.setattr(stills_trailer.requests, "get", get)
    rows = list(stills_trailer.episode_candidates(film))
    assert urls == ["https://api.themoviedb.org/3/tv/7/season/2"]
    assert len(rows) == 1 and rows[0]["season"] == 2
    assert rows[0]["production_id"] == 7 and rows[0]["episode"] == 1


@pytest.mark.parametrize("updates", [
    {"kind": "movie"}, {"id": True}, {"id": "7"},
    {"source": "https://www.themoviedb.org/tv/999"},
    {"source": "https://example.com/show/7"},
    {"requested_season": "not-a-season"}, {"requested_season": 0}, {"requested_season": False},
])
def test_unverified_gallery_identity_never_triggers_external_requests(monkeypatch, updates):
    monkeypatch.setenv("TMDB_READ_TOKEN", "test")
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid identity must not call TMDB")
    monkeypatch.setattr(stills_trailer.requests, "get", forbidden)
    assert list(stills_trailer.episode_candidates({**TV_FILM, **updates})) == []


def test_missing_token_skips_optional_gallery_without_network(monkeypatch):
    monkeypatch.delenv("TMDB_READ_TOKEN", raising=False)
    monkeypatch.setattr(stills_trailer.requests, "get",
                        lambda *args, **kwargs: pytest.fail("No token, no authenticated request"))
    assert list(stills_trailer.episode_candidates(TV_FILM)) == []


def test_optional_metadata_outage_is_bounded_and_never_leaks_error_text(monkeypatch, capsys):
    monkeypatch.setenv("TMDB_READ_TOKEN", "test")
    calls = []
    def unavailable(url, **kwargs):
        calls.append(url)
        raise stills_trailer.requests.RequestException("private-token-in-exception")
    monkeypatch.setattr(stills_trailer.requests, "get", unavailable)
    assert list(stills_trailer.episode_candidates(TV_FILM)) == []
    assert len(calls) == stills_trailer.MAX_EPISODE_PAGES
    assert "private-token-in-exception" not in capsys.readouterr().out


def test_duplicate_pixels_cannot_satisfy_the_verified_image_minimum(monkeypatch, tmp_path):
    monkeypatch.setattr(stills_trailer, "fetch_original", lambda path, cache: picture(0))
    with pytest.raises(stills_trailer.StillsFallbackError) as result:
        stills_trailer.build(FILM, tmp_path / "duplicates.mp4", tmp_path)
    assert result.value.reason == "insufficient_verified_stills"
    assert result.value.image_count == 1


def test_fallback_diagnostics_retain_safe_image_failure_reason(monkeypatch, tmp_path, capsys):
    def unavailable(*args, **kwargs):
        raise stills_trailer.StillsFallbackError("Private internal error details",
                                                 reason="insufficient_verified_stills", image_count=1)
    monkeypatch.setattr(stills_trailer, "build", unavailable)
    with pytest.raises(PipelineError, match="Original download failure"):
        footage._stills_or_raise(TV_FILM, tmp_path, tmp_path / "x.mp4", False,
                                PipelineError("Original download failure"))
    output = capsys.readouterr().out
    assert "insufficient_verified_stills" in output and "usable_images=1" in output
    assert "Private internal error details" not in output


def test_native_still_detail_caps_intermediate_canvas(monkeypatch):
    monkeypatch.setenv("VIDEO_RESOLUTION", "2160")
    assert stills_trailer._render_size([Image.new("RGB", (1920, 1080)),
                                       Image.new("RGB", (1280, 720))]) == (1280, 720)
    monkeypatch.setenv("VIDEO_RESOLUTION", "720")
    assert stills_trailer._render_size([Image.new("RGB", (3840, 2160))]) == (1280, 720)


@pytest.mark.parametrize("data", [
    {"season_number": True, "episodes": [episode(1)]},
    {"season_number": 2, "episodes": [episode(1, season=2)]},
    {"season_number": 1, "episodes": [episode(1, show=True), episode(2, season=True)]},
])
def test_malformed_or_wrong_season_metadata_is_not_identity_evidence(monkeypatch, data):
    monkeypatch.setenv("TMDB_READ_TOKEN", "test")
    monkeypatch.setattr(stills_trailer.requests, "get",
                        lambda *args, **kwargs: SimpleNamespace(status_code=200, json=lambda: data))
    assert list(stills_trailer.episode_candidates({**TV_FILM, "requested_season": 1})) == []
