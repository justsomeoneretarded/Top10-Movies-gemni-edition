#!/usr/bin/env bash
# Run inside the required resource guard. Advisory planning must not cancel GHA.
set -euo pipefail
plan_seconds="${OPTIONAL_PLAN_SECONDS:-2700}"
if [[ ! "$plan_seconds" =~ ^[1-9][0-9]*$ ]] || (( plan_seconds > 2700 )); then
  echo "Invalid optional outline budget" >&2
  exit 2
fi
trap 'exit 130' INT
trap 'exit 143' TERM
plan_status=0
timeout --signal=TERM --kill-after=15s "${plan_seconds}s" bash scripts/produce_guarded.sh || plan_status=$?
if [ "$plan_status" -eq 130 ] || [ "$plan_status" -eq 143 ]; then
  exit "$plan_status"
fi
python3 - "$plan_status" "$plan_seconds" <<'PY'
import json
import sys
from pathlib import Path
status, seconds = map(int, sys.argv[1:])
root = Path("work/runner-diagnostics")
root.mkdir(parents=True, exist_ok=True)
receipt = {"phase": "optional_outline", "exit_code": status, "budget_seconds": seconds,
           "status": "completed" if status == 0 else "unavailable",
           "does_not_attest_model_output_quality": True}
(root/"outline-result.json").write_text(json.dumps(receipt)+"\n")
PY
if [ "$plan_status" -ne 0 ]; then
  echo "::warning title=Optional episode outline::Outline unavailable within its bounded attempt. Review writers retain the full brief and verified story material."
fi
exit 0
