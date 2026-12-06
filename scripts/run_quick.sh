#!/usr/bin/env bash
# Quick re-check (2 seeds, temperature 0.1 by default): bash scripts/run_quick.sh <prefix> <seed>... -- <part>...
# Result files are renamed <prefix><seed>-*. Progress in eval/quick.log. 30-minute limit per part.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}; LOG=eval/quick.log
prefix=$1; shift; seeds=(); while [ "$1" != "--" ]; do seeds+=("$1"); shift; done; shift
for seed in "${seeds[@]}"; do
  export BANK_TEMPERATURE=${BANK_TEMPERATURE:-0.1} BANK_SEED=$seed
  for part in "$@"; do
    echo "$(date '+%F %H:%M:%S') start $prefix$seed $part" >> "$LOG"
    if timeout 1800 $PY -m eval.run_eval --part "$part" >> "$LOG" 2>&1; then
      (cd eval/results && for f in 2026*-$part.*; do mv "$f" "$prefix$seed-$f"; done)
      echo "$(date '+%F %H:%M:%S') done  $prefix$seed $part" >> "$LOG"
    else
      echo "$(date '+%F %H:%M:%S') FAILED $prefix$seed $part" >> "$LOG"; rm -f eval/results/2026*-$part.*
    fi
  done
done
echo "$(date '+%F %H:%M:%S') ALL DONE $prefix" >> "$LOG"
