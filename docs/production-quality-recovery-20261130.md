# Production quality recovery — 30 November 2026

This change follows inspection of the finished sci-fi comparisons and watchlist productions. Source count and successful export alone did not establish editorial quality.

## Behavior

- A final evidence-linked story pass checks roles and relationships against bounded story excerpts. Proposed revisions must preserve rank/title, a complete body, and actual source quotations. Unavailable or invalid revisions retain the complete draft and are reported honestly. This is not a guarantee of factual correctness.
- Wikipedia enrichment includes bounded premise and character-role excerpts. A partial cast list never establishes the protagonist, a crew size, or allies.
- The final story pass can replace an abstract opening with a source-backed concrete situation; the final intro uses up to two complete sentences. A sentence is never sliced to hit a duration. Auto review length receives planning guidance without padding or a fatal runtime gate.
- Standalone rank announcements normalize ASR's “1. Title” versus “Number 1: Title” only when the numerical rank agrees. Rank/title omissions, substitutions and added speech remain rejected. Normal review verification is unchanged.
- Peak ranking prioritizes evidence of a genre-appropriate event over loudness/motion normalized within one trailer; a quiet trailer no longer earns a strong hook merely by ranking its own shots.
- Selected opening, preview, native and narrated intervals receive bounded local OCR checks beyond the midpoint, using the renderer's FFmpeg seek and a single low-resolution decode per selected interval. Review-star cards, quoted review slates, plural director credits and poster/key-art candidates are excluded. A contrast-normalized sparse-text fallback and bounded glyph-row isolation handle graphic lettering missed by paragraph OCR. When every shortlisted excerpt crosses a card, a checked clean held frame is preferred to aborting an optional preview. Missing OCR or an exhausted optional budget is reported as unavailable rather than certified clean; previously detected bad frames remain blocked after the budget is spent.
- When a short, strong complete visual scene lacks verified original sound, at most one such pause per review can use the music bed. It is explicitly muted, has no invented dialogue/captions, is checked for cards, and is never counted as verified native audio.
- Thumbnail compositions 1 and 2 retain their composition paths. Options 3–10 compare focal full-bleed crops and pairs, avoid portrait strips on blurred padding, use a gentler grade, and include genre/content review of independently discovered photos. Reused designs are explicitly reported. Discovery failure remains nonfatal; 6–10 remain still-image-only.

## Outputs and safeguards

The package adds `story-review.json` and `selected-window-review.json`; thumbnail provenance includes `near_duplicate_of`. Speech, source identity, decode and AV guards remain in place. No selected narrator/model, workflow resolution setting, resource reserve, retention policy, Python/model cache or paid/free policy changes.

Episode/shot policy namespaces change so stale creative results do not bypass new checks. These are cache namespaces, not deletion of model/Python caches.

## Validation

Offline regressions cover the observed short rank transcripts, role reversal using an unrelated fictional title, invalid/missing source quotes, unavailable providers/OCR, interval-edge cards, alternative preview selection, complete-sentence intros, crop padding and duplicate composition penalties. Run the full existing pytest suite in each repository. Production quality must still be assessed from final scripts, sampled footage, thumbnails and actual listening; passing technical tests is not proof of natural speech or excellent editing.
