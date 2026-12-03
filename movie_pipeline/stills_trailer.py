"""Fallback footage when no trailer can be downloaded: the film's official TMDB images.

If YouTube refuses every route (and no Vimeo copy exists), a film would otherwise stop
the whole video. Instead its TMDB backdrops become a calm "trailer": each image held for
about six seconds with a slow zoom or pan, hard cuts between images, and silent audio
(the music bed carries the section). The rest of the pipeline treats it like any trailer,
and the run, the description notes and review.html say which film used stills.
"""
from __future__ import annotations

import io
import hashlib
import os
import re
from pathlib import Path

import requests
from PIL import Image

from .core import PipelineError, duration, ffmpeg, key, save_json
from .video_settings import export_size

TMDB_ORIGINAL = "https://image.tmdb.org/t/p/original"
SECONDS_PER_IMAGE = 6.0
MIN_IMAGES = 5
MAX_IMAGES = 14
MAX_IMAGE_ATTEMPTS = 28
MAX_EPISODE_PAGES = 2
# (zoom, horizontal offset as a share of the free margin) as functions of t in 0..1. Applied
# with the perspective filter, which samples between pixels, so moves are smooth with no shimmer.
MOTIONS = (
    ("(1+0.10*T)", "0"),            # slow push in
    ("(1.10-0.10*T)", "0"),         # slow pull out
    ("1.10", "(2*T-1)"),            # pan left to right
    ("1.10", "(1-2*T)"),            # pan right to left
)


def ken_burns(frames: int, index: int) -> str:
    """Perspective-filter motion for one still: eased zoom or pan over ``frames`` frames."""
    zoom, offset = MOTIONS[index % len(MOTIONS)]
    t = f"min(1,in/{max(1, frames - 1)})"
    eased = f"(({t})*({t})*(3-2*({t})))"
    zoom, offset = zoom.replace("T", eased), offset.replace("T", eased)
    half_w, half_h = f"(W/(2*{zoom}))", f"(H/(2*{zoom}))"
    cx = f"(W/2+{offset}*(W/2-{half_w}))"
    left, right, top, bottom = f"({cx}-{half_w})", f"({cx}+{half_w})", f"(H/2-{half_h})", f"(H/2+{half_h})"
    return (f"perspective=x0='{left}':y0='{top}':x1='{right}':y1='{top}':x2='{left}':y2='{bottom}':"
            f"x3='{right}':y3='{bottom}':interpolation=cubic:eval=frame")


def fetch_original(path: str, cache: Path) -> Image.Image | None:
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{key('tmdb-original', path)}.jpg"
    if not target.exists():
        try:
            response = requests.get(TMDB_ORIGINAL + path, timeout=40)
            response.raise_for_status()
            Image.open(io.BytesIO(response.content)).verify()
            target.write_bytes(response.content)
        except (requests.RequestException, OSError, ValueError):
            return None
    try:
        return Image.open(target).convert("RGB")
    except OSError:
        return None



class StillsFallbackError(PipelineError):
    """Safe structured fallback evidence; never include request credentials."""
    def __init__(self, message: str, *, reason: str, image_count: int):
        super().__init__(message)
        self.reason = reason
        self.image_count = image_count


def _image_path(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"/[A-Za-z0-9_-]+\.(?:jpg|jpeg|png|webp)", value, re.I))


def episode_candidates(film: dict):
    """Bounded episode galleries anchored to an already verified TMDB show ID.

    This enriches a sparse backdrop gallery; it is not a new title search.
    An explicit season never falls through into a different season.
    """
    identifier = film.get("tmdb_id") if film.get("tmdb_id") is not None else film.get("id")
    token = os.getenv("TMDB_READ_TOKEN", "").strip()
    source = film.get("tmdb_source") or film.get("source")
    if (film.get("kind") != "tv" or type(identifier) is not int or identifier <= 0
            or source != f"https://www.themoviedb.org/tv/{identifier}" or not token):
        return
    requested = film.get("requested_season")
    if requested is None:
        requested = film.get("season")
    if isinstance(requested, dict):
        requested = requested.get("season_number")
    if requested is not None:
        if isinstance(requested, bool) or not str(requested).isdigit() or int(requested) < 1:
            return
        seasons = [int(requested)]
    else:
        seasons = [1, 2]
    for season in seasons[:MAX_EPISODE_PAGES]:
        endpoint = f"https://api.themoviedb.org/3/tv/{identifier}/season/{season}"
        try:
            response = requests.get(endpoint, headers={"Authorization": "Bearer " + token},
                                    timeout=(5, 15), allow_redirects=False)
            if response.status_code != 200:
                continue
            data = response.json()
        except (requests.RequestException, ValueError, TypeError):
            continue
        if (not isinstance(data, dict) or type(data.get("season_number")) is not int
                or data["season_number"] != season):
            continue
        episodes = data.get("episodes")
        if not isinstance(episodes, list):
            continue
        for episode in episodes[:MAX_IMAGE_ATTEMPTS]:
            if (not isinstance(episode, dict)
                    or type(episode.get("show_id", identifier)) is not int
                    or episode.get("show_id", identifier) != identifier
                    or type(episode.get("season_number", season)) is not int
                    or episode.get("season_number", season) != season
                    or type(episode.get("episode_number")) is not int
                    or episode["episode_number"] < 1
                    or not _image_path(episode.get("still_path"))):
                continue
            yield {"path": episode["still_path"], "source": "tmdb_episode",
                   "production_id": identifier, "season": season,
                   "episode": episode["episode_number"]}



def _render_size(images: list[Image.Image]) -> tuple[int, int]:
    """Do not pre-upscale fallback assets and misreport them as native footage."""
    from .video_settings import SIZES
    requested = export_size()
    detail = min(min(image.height, image.width * 9 / 16) for image in images)
    if requested[1] <= detail:
        return requested
    return SIZES[max(height for height in SIZES if height <= detail)]


def build(film: dict, path: Path, work: Path) -> Path:
    """Use verified HD backdrops, enriching sparse TV galleries with episode stills."""
    images, provenance = [], []
    attempted, fingerprints = set(), set()

    def append(candidate):
        image_path = candidate.get("path")
        if (not _image_path(image_path) or image_path in attempted
                or len(attempted) >= MAX_IMAGE_ATTEMPTS or len(images) >= MAX_IMAGES):
            return
        attempted.add(image_path)
        image = fetch_original(image_path, work / "stills-fallback")
        if image is None or image.width < 1280 or image.height < 720:
            return
        fingerprint = hashlib.sha256(image.tobytes()).hexdigest()
        if fingerprint in fingerprints:
            return
        fingerprints.add(fingerprint)
        images.append(image)
        provenance.append({**candidate, "width": image.width, "height": image.height,
                           "pixel_sha256": fingerprint})

    for image_path in (film.get("backdrops") or [])[:MAX_IMAGES]:
        append({"path": image_path, "source": "tmdb_backdrop",
                "production_id": film.get("tmdb_id") or film.get("id")})
    if len(images) < MIN_IMAGES:
        for candidate in episode_candidates(film):
            append(candidate)
            if len(images) >= MIN_IMAGES or len(attempted) >= MAX_IMAGE_ATTEMPTS:
                break
    if len(images) < MIN_IMAGES:
        raise StillsFallbackError(
            f"Only {len(images)} usable TMDB images for {film.get('title')} after bounded verified galleries; "
            f"a stills fallback needs {MIN_IMAGES} distinct HD images.",
            reason="insufficient_verified_stills", image_count=len(images))
    requested_height = export_size()[1]
    width, height = _render_size(images)
    fps = 30
    frames = int(SECONDS_PER_IMAGE * fps)
    inputs, filters = [], []
    folder = work / "stills-fallback" / f"{film.get('kind', 'movie')}-{film.get('id', 'x')}"
    folder.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        frame = folder / f"{index:02}.jpg"
        image.save(frame, quality=95)
        inputs += ["-loop", "1", "-framerate", fps, "-i", frame]
        filters.append(f"[{index}:v]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
                       f"crop={width}:{height},trim=end_frame={frames},setpts=PTS-STARTPTS,format=yuv444p,"
                       f"{ken_burns(frames, index)},setsar=1,format=yuv420p[s{index}]")
    graph = ";".join(filters) + ";" + "".join(f"[s{i}]" for i in range(len(images))) + f"concat=n={len(images)}:v=1:a=0[v]"
    total = len(images) * SECONDS_PER_IMAGE
    ffmpeg(*inputs, "-f", "lavfi", "-t", total, "-i", "anullsrc=r=48000:cl=stereo", "-filter_complex", graph,
           "-map", "[v]", "-map", f"{len(images)}:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-c:a", "aac", "-b:a", "128k", "-t", total, path)
    if duration(path) < 25:
        raise StillsFallbackError("Stills fallback came out too short.",
                                  reason="short_render", image_count=len(images))
    episode_count = sum(row["source"] == "tmdb_episode" for row in provenance)
    save_json(path.with_suffix(".json"), {
        "source": f"TMDB images for {film.get('title')} (stills fallback; no trailer could be downloaded)",
        "title": film.get("title"), "stills_fallback": True,
        "images": len(images), "episode_images": episode_count, "image_provenance": provenance,
        "requested_height": requested_height, "render_width": width, "render_height": height,
        "source_width": min(image.width for image in images),
        "source_height": min(image.height for image in images),
        "quality_selection_version": 2,
    })
    print(f"Stills fallback built for {film.get('title')}: {len(images)} distinct TMDB images "
          f"({episode_count} episode stills), {total:.0f}s.", flush=True)
    return path
