"""The YouTube uploader with a fake API: slot choice, duplicate protection, thumbnail and subtitles."""
from datetime import datetime, timezone
import json

import pytest

from scripts import youtube_upload as yt

CHANNEL = "UC" + "a" * 22


class Call:
    def __init__(self, result):
        self.result = result

    def execute(self, num_retries=0):
        return self.result


class FakeInsert:
    count = 0

    def next_chunk(self, num_retries=0):
        FakeInsert.count += 1
        return None, {"id": "abcdefghijk" if FakeInsert.count == 1 else f"video{FakeInsert.count:06d}"}


class FakeYouTube:
    def __init__(self, videos=(), channel=CHANNEL):
        self.videos_on_channel, self.channel, self.inserted, self.thumbnail = list(videos), channel, None, None
        self.playlists_on_channel, self.playlist_items, self.refuse_inserts = [], [], 0
        self.caption_tracks = []

    def channels(self):
        fake = self

        class Channels:
            def list(self, **_):
                return Call({"items": [{"id": fake.channel, "contentDetails": {"relatedPlaylists": {"uploads": "UU"}}}]})
        return Channels()

    def videos(self):
        fake = self

        class Videos:
            def list(self, **_):
                return Call({"items": fake.videos_on_channel})

            def insert(self, part, body, notifySubscribers, media_body):
                fake.inserted = body
                return FakeInsert()
        return Videos()

    def playlists(self):
        fake = self

        class Playlists:
            def list(self, **_):
                return Call({"items": fake.playlists_on_channel})

            def insert(self, part, body):
                fake.playlists_on_channel.append({"id": "PLnew", "snippet": body["snippet"]})
                return Call({"id": "PLnew"})
        return Playlists()

    def playlistItems(self):
        fake = self

        class Items:
            def list(self, playlistId=None, videoId=None, **_):
                if videoId:
                    return Call({"items": [{"id": "x"} for item in fake.playlist_items
                                           if item["resourceId"]["videoId"] == videoId and item["playlistId"] == playlistId]})
                return Call({"items": [{"contentDetails": {"videoId": v["id"]}} for v in fake.videos_on_channel]})

            def insert(self, part, body):
                if fake.refuse_inserts:
                    fake.refuse_inserts -= 1
                    raise RuntimeError("not ready")
                fake.playlist_items.append(body["snippet"])
                return Call({})
        return Items()

    def captions(self):
        fake = self

        class Captions:
            def list(self, part, videoId):
                return Call({"items": [{"snippet": s} for s in fake.caption_tracks if s["videoId"] == videoId]})

            def insert(self, part, sync, body, media_body):
                fake.caption_tracks.append(body["snippet"])
                return Call({"id": "cap"})
        return Captions()

    def thumbnails(self):
        fake = self

        class Thumbnails:
            def set(self, videoId, media_body):
                fake.thumbnail = videoId
                return Call({})
        return Thumbnails()


@pytest.fixture(autouse=True)
def fresh_ids(monkeypatch):
    FakeInsert.count = 0
    monkeypatch.setattr(yt.time, "sleep", lambda seconds: None)


@pytest.fixture
def kit(tmp_path):
    (tmp_path / "final-video.mp4").write_bytes(b"\0" * 1024)
    (tmp_path / "thumbnail-01.jpg").write_bytes(b"\xff\xd8\xff" + b"\0" * 100)
    (tmp_path / "recommended-title.txt").write_text("10 Insane Prison Escape Movies You Must Watch\n")
    (tmp_path / "description.txt").write_text("Ranked.\n\n00:00 Intro\n")
    (tmp_path / "tags.txt").write_text("prison escape movies, best movies\n")
    (tmp_path / "subtitles.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nHello\n")
    return yt.load_kit(tmp_path)


NOON = datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc)


def test_next_slot_skips_taken_days_and_needs_lead_time():
    hours = (15,)
    assert yt.next_slot(set(), NOON, hours) == datetime(2026, 12, 15, 15, tzinfo=timezone.utc)
    late = datetime(2026, 12, 15, 14, 50, tzinfo=timezone.utc)
    assert yt.next_slot(set(), late, hours) == datetime(2026, 12, 16, 15, tzinfo=timezone.utc)
    taken = {datetime(2026, 12, 15, 15, tzinfo=timezone.utc)}
    assert yt.next_slot(taken, NOON, hours) == datetime(2026, 12, 16, 15, tzinfo=timezone.utc)


def test_upload_schedules_privately_with_thumbnail_and_subtitles(kit):
    service = FakeYouTube(videos=[{"id": "zzzzzzzzzzz", "snippet": {"tags": []},
                                   "status": {"publishAt": "2026-12-15T15:00:00Z"}}])
    receipt = yt.upload(kit, service, CHANNEL, "123", now=NOON, hours=(15,))
    status = service.inserted["status"]
    assert status["privacyStatus"] == "private" and status["publishAt"] == "2026-12-16T15:00:00Z"
    assert service.inserted["snippet"]["tags"][0] == "movieranks-run-123"
    assert service.inserted["snippet"]["categoryId"] == "1"
    assert service.inserted["snippet"]["title"] == "10 Insane Prison Escape Movies You Must Watch"
    assert receipt["url"] == "https://youtu.be/abcdefghijk" and receipt["thumbnail"] and receipt["subtitles"]
    assert service.caption_tracks == [{"videoId": "abcdefghijk", "language": "en", "name": "English", "isDraft": False}]
    text = yt.summary(receipt)
    assert "18:00" in text and "End screen" in text and "English track added" in text


def test_rerun_never_uploads_twice_but_adds_missing_subtitles(kit):
    service = FakeYouTube(videos=[{"id": "existing123", "snippet": {"tags": ["movieranks-run-123"]}, "status": {}}])
    receipt = yt.upload(kit, service, CHANNEL, "123", now=NOON, hours=(15,))
    assert receipt["status"] == "already_uploaded" and service.inserted is None
    assert receipt["subtitles"] and len(service.caption_tracks) == 1
    yt.upload(kit, service, CHANNEL, "123", now=NOON, hours=(15,))
    assert len(service.caption_tracks) == 1  # never a second English track


def test_missing_subtitles_still_upload_the_video(kit):
    kit["subtitles"] = None
    service = FakeYouTube()
    receipt = yt.upload(kit, service, CHANNEL, "5", now=NOON, hours=(15,))
    assert receipt["status"] == "scheduled" and not receipt["subtitles"] and not service.caption_tracks


def test_wrong_channel_and_bad_settings_are_refused(kit, monkeypatch):
    with pytest.raises(yt.UploadError, match="but YOUTUBE_CHANNEL_ID is"):
        yt.upload(kit, FakeYouTube(channel="UC" + "b" * 22), CHANNEL, "1", now=NOON)
    with pytest.raises(yt.UploadError, match="UC"):
        yt.upload(kit, FakeYouTube(), "@myhandle", "1", now=NOON)
    monkeypatch.setenv("YOUTUBE_PUBLISH_HOURS_UTC", "25")
    with pytest.raises(yt.UploadError):
        yt.publish_hours()


def test_metadata_fits_youtube_limits(tmp_path, kit):
    tags = yt.limit_tags([f"tag number {index}" for index in range(100)])
    assert sum(len(tag) + 2 for tag in tags) + len(tags) - 1 <= 500
    assert len(yt.limit_title("x" * 300)) == 100
    assert len(yt.limit_description("é" * 4000).encode()) <= 5000
    assert yt.main([str(kit["folder"]), "--dry-run"]) == 0
    missing = tmp_path / "empty"
    missing.mkdir()
    assert yt.main([str(missing), "--dry-run"]) == 1
    json.dumps(yt.summary({"status": "already_uploaded", "url": "u"}))


def test_playlist_is_found_or_created(kit):
    service = FakeYouTube()
    receipt = yt.upload(kit, service, CHANNEL, "7", now=NOON, hours=(15,), playlist_name="Movie Rankings")
    assert receipt["playlist"] == "Movie Rankings" and service.playlist_items[0]["playlistId"] == "PLnew"
    service.inserted, service.videos_on_channel = None, []
    yt.upload(kit, service, CHANNEL, "8", now=NOON, hours=(15,), playlist_name="movie rankings")
    assert len(service.playlists_on_channel) == 1 and len(service.playlist_items) == 2


def test_the_studio_choice_is_uploaded_as_thumbnail(kit):
    folder = kit["folder"]
    (folder / "thumbnail-07.jpg").write_bytes(b"\xff\xd8\xff" + b"\0" * 100)
    (folder / "thumbnail-choice.json").write_text(json.dumps({"file": "thumbnail-07.jpg"}))
    assert yt.load_kit(folder)["thumbnail"].name == "thumbnail-07.jpg"
    (folder / "thumbnail-choice.json").write_text(json.dumps({"file": "../secret.jpg"}))
    assert yt.load_kit(folder)["thumbnail"].name == "thumbnail-01.jpg"
    service = FakeYouTube()
    (folder / "thumbnail-choice.json").write_text(json.dumps({"file": "thumbnail-07.jpg"}))
    receipt = yt.upload(yt.load_kit(folder), service, CHANNEL, "9", now=NOON, hours=(15,))
    assert receipt["thumbnail_file"] == "thumbnail-07.jpg" and "thumbnail-07.jpg set" in yt.summary(receipt)


def test_an_exact_publish_time_is_used(kit, monkeypatch):
    monkeypatch.setenv("YOUTUBE_PUBLISH_AT", "2026-12-25T04:00:00Z")
    service = FakeYouTube()
    yt.upload(kit, service, CHANNEL, "11", now=datetime(2026, 12, 24, 16, 0, tzinfo=timezone.utc), hours=(15,))
    assert service.inserted["status"]["publishAt"] == "2026-12-25T04:00:00Z"


def test_a_publish_time_already_past_goes_out_as_soon_as_possible(kit, monkeypatch):
    monkeypatch.setenv("YOUTUBE_PUBLISH_AT", "2026-12-25T04:00:00Z")
    service = FakeYouTube()
    yt.upload(kit, service, CHANNEL, "12", now=datetime(2026, 12, 25, 5, 30, 20, tzinfo=timezone.utc), hours=(15,))
    assert service.inserted["status"]["publishAt"] == "2026-12-25T05:46:00Z"
    monkeypatch.setenv("YOUTUBE_PUBLISH_AT", "tomorrow")
    with pytest.raises(yt.UploadError):
        yt.requested_slot(NOON)
