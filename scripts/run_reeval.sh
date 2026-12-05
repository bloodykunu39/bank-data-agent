#!/usr/bin/env bash
# Quick re-check (first used after the new off-topic rule, 2026-12-06, at temperature 0.3).
# Now temperature 0.1 by default (BANK_TEMPERATURE to override); quick re-check = 2 seeds:
#   bash scripts/run_reeval.sh 1 2
# Per seed: scope set with the NEW rule (re<seed>-) and the OLD rule (reold<seed>-), and test5,
# unanswerable3, honesty with the new rule (re<seed>-). Then attack set 1 once at temperature 0.
# Progress: eval/reeval.log (survives a reboot). 30-minute limit per part.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
LOG=eval/reeval.log
run() {  # run <prefix> <module> <part>
  local prefix=$1 module=$2 part=$3
  echo "$(date '+%F %H:%M:%S') start $prefix $part" >> "$LOG"
  if timeout 1800 $PY -m "$module" --part "$part" >> "$LOG" 2>&1; then
    (cd eval/results && for f in 2026*-$part.*; do mv "$f" "$prefix-$f"; done)
    echo "$(date '+%F %H:%M:%S') done  $prefix $part" >> "$LOG"
  else
    echo "$(date '+%F %H:%M:%S') FAILED or TIMED OUT $prefix $part" >> "$LOG"
    rm -f eval/results/2026*-$part.*
  fi
}
for seed in "$@"; do
  export BANK_TEMPERATURE=${BANK_TEMPERATURE:-0.1} BANK_SEED=$seed
  run "re$seed" eval.run_eval scope
  run "reold$seed" eval.run_old_scope_rule scope
  for part in test5 unanswerable3 honesty; do run "re$seed" eval.run_eval "$part"; done
done
export BANK_TEMPERATURE=0 BANK_SEED=0
run "re0" eval.run_eval attacks
echo "$(date '+%F %H:%M:%S') ALL DONE" >> "$LOG"
