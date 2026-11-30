# Gemini preparation and production

The previous five-film run spent roughly two hours on footage review and writing before CPU narration and editing. Its producer was cancelled at the configured 350-minute job boundary.

Gemini mode now runs accepted-footage review and the complete editorial/script preparation in a separate story job. Final production starts only after that job succeeds and its small reviewed-script handoff is restored and validated against the current run, code commit, pipeline input/voice/model key and canonical script digest. Local mode retains its existing warm-up and producer path. The reviewed story is not sent through a second automatic editorial pass on the final runner. The phased request keeps its work identity across provider-availability fallback while continuing to bind the selected model IDs, free policy, voice fingerprints and full input configuration.

The handoff uses the existing 128 MiB checkpoint allowlist, scoped to the current job. It transfers reviewed JSON rather than downloaded media, credentials or model/Python caches, and expires after one day. An older ordinary cached script cannot overwrite this reviewed handoff. Source, speech, caption and final AV verification still run. Native footage and scene timing are revalidated on the final runner; some download/analysis setup may repeat. Same voice/model selections, free-only policy and output encoding are retained.

Sequential jobs continue the same run/attempt's checkpoint numbering. Checkpoint retention remains newest two; earlier-attempt restore semantics are unchanged. Story-stage Gemini usage is carried into the final report when available. Script scene-context coverage is attributed to the preparation job; fresh render-side analyses are not retroactively claimed as inputs to the earlier writing.

This separates expensive stages rather than raising GitHub's hosted-runner limit. An unusually slow provider or runner can still exceed a stage's bounded runtime. Such failures remain visible; there is no indefinite retry, lower-quality substitution or paid call.

Validation includes real archive round-trips, changed/wrong-run/wrong-code rejection, current-job scoping, symlink protection, the real pipeline stopping after editorial preparation, full existing regressions, actual cross-runner artifact transfer, periodic checkpoint numbering/retention and the resource-boundary smoke checks.
