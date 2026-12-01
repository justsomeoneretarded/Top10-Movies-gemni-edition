# Parallel production stages

The normal Generate Video workflow keeps its input controls and the selected
models, reference voice, pacing, source quality, captions and final checks.

1. Research resolves the complete list. Music, primary footage and the optional
   local outline can start independently. Gemini source/API phases are serialized.
2. Accepted footage is prepared in ordered primary/extra rounds and analysed
   before writing. Source metadata reaches writers without transferring videos.
3. Independent review writers run up to four at a time locally. Gemini writers
   run one at a time and retain their existing free-tier rate/attempt limits.
   A failed optional outline cannot skip writers or restart planning in every worker.
   Its 45-minute process budget returns an advisory result before the hosted job timeout.
4. One editorial job assembles completed drafts and freezes the reviewed episode,
   rank announcements and packaging before speech. Soft runtime/depth guidance
   happens before recording; narration is never discarded for a later clock rewrite.
5. The intro worker establishes the real speaker/backend contract. Local verified
   voice workers then run up to four at a time; registered cloud speech stays serial.
   Existing recognition, bounded same-voice recovery and pitch-preserving pace
   processing are retained. Every audio file and caption clock is hash-bound to
   the exact frozen script, selected reference, inputs, workflow run and code.
6. Render requires complete source/script/voice handoffs. It still plans coherent
   scenes, edits, mixes, generates thumbnails, checks the final export and packages
   the outputs. It cannot silently regenerate an episode's missing writing/voice.

Use GitHub's **Re-run failed jobs** for a transient failure of a correctly aligned
run. Successful sibling stages remain available. New code requires a new request.
Missing or mismatched handoffs are actionable errors rather than a hidden serial
fallback. Optional original-media scenes and stylistic duration goals stay soft.

Each worker has its own recovery checkpoint namespace and newest-two retention.
Completed stage artifacts expire after one day, final output after two days.
Model/Python caches remain in their existing cache locations and policies.
Primary videos are reused from their existing artifacts; only new/refreshed
source videos need another transfer, and only the render job downloads that pool.

Parallelism reduces the time on the critical path; it is not a promise of an
instant run. GitHub account queue/concurrency limits still apply. Separate jobs
can exceed six hours in total, while each hosted job remains under GitHub's
six-hour maximum. Long rendering, unavailable sources, model errors or failed
technical verification can still require an isolated retry.

The parallel-stage smoke workflow uses explicitly synthetic media and no AI calls.
It checks real artifact transport, source hashes, isolated voice packets, caption
clocks, resource containment, per-worker checkpoint retention and a real AV decode.
It does not measure narration quality or subjective creative quality.
