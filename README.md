# MOVIE RANKS — Gemini edition

Independent Gemini-first copy of the normal [Top10-Movies](https://github.com/justsomeoneretarded/Top10-Movies) pipeline. Source baseline: main commit `5daddc9c891dc39664e47084405223daccb53673`, with the pre-Graphify production code from `c6f82a62`. The normal and 2.0-ish repositories are untouched. Original asset hashes and modes are recorded in [BASELINE.json](BASELINE.json).

Run **[Generate Video — Gemini](https://github.com/justsomeoneretarded/Top10-Movies-gemni-edition/actions/workflows/generate-video.yml)** on main. Enter the same title, brief, title/year list, narrator, duration and 4K preference used in the normal repository. The additional backend selector defaults to **Gemini with local fallback**; **Local** keeps the original route.

## What Gemini does

| Stage | Primary route | Existing fallback |
|---|---|---|
| Research | Retrieved public source pages, with Gemini 3.8 Flash extracting verified identity, premise and story details | Verified TMDB research plus optional Wikipedia |
| Script and packaging | Gemini 3.8 Flash for episode planning, narration, editorial passes, title/description and thumbnail concepts | Existing Gemma 4 12B/Ollama writer, fetched only when needed |
| Frame understanding | Gemini 3.8 Flash describes the actual trailer frames | Existing local Qwen vision and image matching |
| Native scene selection | Bounded public-YouTube analysis gives approximate visual interest windows | Existing local shot/scene analysis and transcript boundaries |
| Thumbnail shot selection | Gemini judges actual candidate frames for expression, clarity, genre fit and logos | Existing image/face heuristics and local composition |
| Narration | Gemini 3.8 Flash TTS **only for an explicitly registered matching custom voice** | Original Chatterbox using the committed narrator reference |

Gemini advice does not bypass correct-title checks, source rejection, finite video bounds, scene continuity, complete dialogue, caption alignment or final AV/speech verification. It cannot guarantee a subjective quality improvement or click-through rate.

The default text/vision model is a current documented free-tier model. If that model returns a genuine unavailable-model response or a final read timeout, the provider may use the documented free Gemini 3.5 Flash-Lite alternative. Actual successful models and fallback events are reported separately from configured model/cache identity. Gemini requests run in one final production process after research, paced by default at one start every twelve seconds. Downloads and music remain parallel. Local mode keeps the original parallel planning/script/voice warm-ups.

## Scene planning (Phase 1)

Gemini now shapes the edit from what the footage actually contains:

1. **Review before download.** For extra trailers and clips, Gemini watches the top two candidates by YouTube link before anything is downloaded. Talking heads, reactions, fan edits, slideshows and mostly-text videos are skipped; the rest are ordered by how much varied, usable footage they hold.
2. **Scene map.** Every accepted source gets a timestamped map: what happens, kind (fight, chase, dialogue, comedy...), energy, useful sound, and whether the sequence is complete on its own. Each scene's start and end are checked against the downloaded file's real cuts; verified scenes are snapped to them, unverified ones are kept as hints only. A review made before download becomes the file's map without a second request.
3. **Script knows the scenes.** The best verified scenes of each title are given to the writer, so narration describes situations the footage can show (it never presents a scene description as a fact).
4. **Review openings.** The scene after each rank and title is chosen for the genre: a fight, chase or danger for action, a complete joke for comedy, a tense exchange for drama.

**Honest reporting.** The run page shows a "Gemini edit review" notice: how many sources have scene maps, how many candidates were watched, rejected or could not be reviewed, and which sources were NOT Gemini-reviewed and why. The full detail is in `gemini-edit-report.json` in the output. Budget: up to 30 videos and 15 minutes of video analysis per run (`GEMINI_VIDEO_BUDGET_SECONDS`).

## Repository secrets

Set these under **Settings → Secrets and variables → Actions**:

- **GEMINI_API**: your Gemini Developer API key. **GEMINI_API_KEY** is also accepted.
- **TMDB_READ_TOKEN**: optional verified-metadata fallback. Use TMDB's API Read Access Token, not its shorter API Key. Successful source-backed Gemini research does not require it.
- **YOUTUBE_COOKIES**: optional Netscape cookie export for yt-dlp when YouTube requires authentication.
- **TELEGRAM_BOT_TOKEN**, **TELEGRAM_CHAT_ID**: optional completion notifications.

Use an **unbilled Free Tier Google project**. Google does not provide a per-request "free only" switch, and model metadata cannot establish a key's billing status. This edition restricts calls to documented free-tier models, excludes paid native image generation and bounds requests/retries. Supplying a key from a billed project can still incur that project's normal API charges. Quotas and availability depend on the Google project.

### Free research and Google Search limits

For a new free-tier project, native Google Search grounding is unavailable. Gemini 2.5's legacy free Search allowance is restricted to prior active users; model catalog listings do not establish inference eligibility.

The default **public_sources** route retrieves bounded Wikipedia search results, actual canonical page URLs and plaintext over a separate unauthenticated connection. Gemini extracts exact source quotations, and Python verifies title/aliases, release year, medium and premise. This is retrieved-source context, **not native Google Search grounding**. Optional TMDB artwork enrichment is identity-checked and never replaces the source-backed synopsis.

Previously eligible projects can explicitly set **GEMINI_RESEARCH_MODE=legacy_google_search** to try the legacy 2.5 Search route, then public sources on failure. This edition never enables paid 3.x Search automatically.

### Why yt-dlp and cookies still exist

Gemini can understand a public YouTube URL. Its response does not contain a downloadable video file. yt-dlp still discovers/acquires source footage; FFmpeg decodes and renders it. Gemini cannot remove YouTube access restrictions or make cookies unnecessary on every runner.

### Warguy and Kit Laser

The original **Warguy, Kit Laser and Female** OGG reference files are copied byte-for-byte. Existing dropdown choices and Warguy default are preserved.

Current Gemini voice replication requires a real clean recording plus a separate real recording of the same adult reading Google's required consent statement. An existing character/synthetic reference alone is insufficient. This repository never invents consent or silently substitutes a stock Gemini speaker.

After legitimate enrollment with Google's Voices API, save the returned custom ID/key as the matching optional Actions secret:

- GEMINI_VOICE_WARGUY
- GEMINI_VOICE_KIT_LASER
- GEMINI_VOICE_FEMALE

Registered IDs start with voice_ or voicekey_. Repository variables with these names are supported for compatibility, but secrets are recommended. Preset names are deliberately not accepted as a substitute for a selected cloned narrator.

Without a registered matching voice, the reference uses Original Chatterbox. A backend is locked for the episode: initial Gemini unavailability may choose local before any Gemini take; once a Gemini take exists, a later failure asks for a retry with the same identity. Parallel voice warm-up is disabled for registered Gemini voices to prevent mixed-speaker archives. Normal local voice warm-up remains available.

## Automatic YouTube upload

Generate Video — Gemini uploads the finished video by default (untick **Upload to YouTube** to skip it), the same way the
soundtrack channel does. Before any work starts the run checks the login settings; after the video is finished,
the `youtube` job uploads it as **private, scheduled** for the next free daily slot, then sets `thumbnail-01.jpg`,
adds `subtitles.srt` as the English subtitle track and, if set, adds it to a playlist. A run never posts twice:
every upload is tagged with its run, and running it again only finishes what was missed.

| Setting | Kind | Purpose |
|---|---|---|
| `YOUTUBE_OAUTH_JSON` | secret | `{"client_id": "...", "client_secret": "...", "refresh_token": "..."}` for the channel (scope `youtube.force-ssl`) |
| `YOUTUBE_CHANNEL_ID` | variable | The channel's `UC...` ID; the upload stops if the login is for another channel |
| `YOUTUBE_PUBLISH_HOURS_UTC` | variable (optional) | Daily publish hours in UTC, e.g. `15` (default, 18:00 Ethiopia time) or `9,15` |
| `YOUTUBE_PLAYLIST` | variable (optional) | Playlist to add each video to (created if missing) |

To retry a failed upload, or post a run made with the box unticked, run **Publish a finished video to YouTube**
with that run's ID (within 2 days, while its package is kept).

End screens cannot be added automatically: YouTube's API has no end-screen support. In YouTube Studio open the
video → Editor → End screen → **Import from video**, and pick an earlier video; it copies the whole layout in one click.

## Output and diagnostics

The normal downloadable package is retained: final video, subtitles, title/description, chapters, ten thumbnails, credits and technical reports. An optional comparison export keeps its existing control.

Additional reports:

- **ai-production-report.json** records configured models, actual backend events and research provenance.
- Per-job **gemini-usage-*.jsonl** and **gemini-preflight-*.json** reports distinguish authenticated access, API results and fallback. They contain no API key, prompt bodies or raw voice keys.
- Retrieved research sources and the research method appear in **sources-and-credits.txt** and the AI report.
- Gemini scene hints are advisory caches alongside accepted footage; local windows and recognized speech remain timing authority.

The default thumbnail path remains actual images/frames composed locally. Gemini native image-generation APIs have no documented free API tier, so they are not called.

Thumbnails 1, 3, 5, 7 and 9 get channel-style text: a big yellow countdown number and 1–3 punchy words ("10 FREAKING GOOD", "10 INSANE" over a red band with the list's subject). Faces are found on the finished picture and the text goes only where no face is, shrinking first; if no clear spot fits, the next design takes the text. Set the `THUMBNAIL_TEXT` variable to `off` to keep all ten text-free.

## Controls and validation

Useful optional repository variables include GEMINI_TEXT_MODEL, GEMINI_VISION_MODEL, GEMINI_RESEARCH_MODE, GEMINI_RESEARCH_MODEL, GEMINI_TTS_MODEL, GEMINI_MAX_REQUESTS, GEMINI_MAX_VIDEO_SECONDS, GEMINI_MIN_INTERVAL_SECONDS, GEMINI_MAX_RETRIES and GEMINI_TIMEOUT_SECONDS. The application rejects models outside its free-tier allowlist.

Defaults bound requests per process/job, pace calls and stop repeated quota/auth failures. Model quota failures do not disable unrelated models. Google quotas are project-wide, so parallel jobs still share those external limits. Optional video analysis is capped and cannot multiply indefinitely with extra sources.

**Tests** runs existing regressions plus mocked provider, research, voice, visual, workflow and integration contracts. **Gemini Live Validation** makes a small bounded real-key check of structured output, frame understanding and verified public-source research without a TMDB token. It does not claim voice-clone enrollment, YouTube download success or subjective video quality.

Model/Python caches, production cleanup and two-day final artifact retention are preserved. New repositories begin with cold caches. Gemini/model/voice fingerprints isolate checkpoints from normal/local runs.

## API documentation

- [Gemini API models](https://ai.google.dev/gemini-api/docs/models)
- [Pricing and free-tier eligibility](https://ai.google.dev/gemini-api/docs/pricing)
- [Search grounding](https://ai.google.dev/gemini-api/docs/generate-content/google-search)
- [Video understanding and public YouTube input](https://ai.google.dev/gemini-api/docs/generate-content/video-understanding)
- [Speech generation](https://ai.google.dev/gemini-api/docs/speech-generation)
- [Voice replication and consent](https://ai.google.dev/gemini-api/docs/voice-replication)
