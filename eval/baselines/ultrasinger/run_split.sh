#!/usr/bin/env bash
# Produce UltraSinger baseline charts for every Reference of the given splits (default: dev test).
# Usage: eval/baselines/ultrasinger/run_split.sh [split ...]
# Resumable: a Reference whose eval/baselines/ultrasinger/<id>.txt exists is skipped. A failed song
# is logged and skipped; the run goes on. Raw UltraSinger output goes to work/ultrasinger/<id>/
# (gitignored), the log to work/ultrasinger/run.log.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT="$ROOT/work/ultrasinger"
LOG="$OUT/run.log"
mkdir -p "$OUT"
[[ $# -gt 0 ]] || set -- dev test

list_refs() {  # "<id>\t<audio path>" per Reference of split $1
  uv run --quiet python -c '
import sys; sys.path.insert(0, "eval")
from run import load_refs, ref_audio
for r in load_refs(sys.argv[1]):
    print(r["id"], ref_audio(r) or "", sep="\t")' "$1"
}

ok=0; skipped=0; failed=0
for split in "$@"; do
  mapfile -t rows < <(list_refs "$split")
  echo "$(date '+%F %T') split $split: ${#rows[@]} References" | tee -a "$LOG"
  for row in "${rows[@]}"; do
    id="${row%%$'\t'*}"; audio="${row#*$'\t'}"
    if [[ -f "eval/baselines/ultrasinger/$id.txt" ]]; then skipped=$((skipped + 1)); continue; fi
    if [[ -z "$audio" ]]; then
      echo "$(date '+%F %T') FAIL $id: no audio" | tee -a "$LOG"; failed=$((failed + 1)); continue
    fi
    start=$SECONDS
    rm -rf "$OUT/$id"
    if eval/baselines/ultrasinger/run.sh "$audio" "$OUT/$id" >"$OUT/$id.log" 2>&1 \
       && uv run --quiet python eval/collect_ultrasinger.py "$OUT/$id" "$id" >>"$OUT/$id.log" 2>&1; then
      echo "$(date '+%F %T') ok   $id ($((SECONDS - start)) s)" | tee -a "$LOG"; ok=$((ok + 1))
    else
      echo "$(date '+%F %T') FAIL $id ($((SECONDS - start)) s, see $OUT/$id.log)" | tee -a "$LOG"
      failed=$((failed + 1))
    fi
  done
done
echo "$(date '+%F %T') done: $ok ok, $skipped skipped, $failed failed" | tee -a "$LOG"
[[ $failed -eq 0 ]]
