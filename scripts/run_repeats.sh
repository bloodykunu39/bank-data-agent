#!/usr/bin/env bash
# Repeated evaluation runs to measure run-to-run variation (step 10).
# For each seed: agent + baseline (with the shared SQL rules), baseline without the rules
# (baseline only), and the agent on unanswerable3 + honesty. Temperature 0.1 (BANK_TEMPERATURE to override);
# full evaluation = 5 seeds (bash scripts/run_repeats.sh 1 2 3 4 5), quick re-check = 2 seeds.
# Result files are renamed rep<seed>-* and repnr<seed>-* (nr = baseline without rules).
# Each part has a 30-minute limit (a stalled model call once hung a run for 50 minutes);
# progress goes to eval/repeats.log, which survives a reboot.
#   bash scripts/run_repeats.sh 1 2 3 4 5
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
LOG=eval/repeats.log
PARTS=${PARTS:-"test6 test5 test4 test3 holdout test2"}
EXTRA=${EXTRA-"unanswerable4 unanswerable3 honesty scope"}   # agent-only parts
NR=${NR:-1}   # 0 = skip the baseline-without-rules runs (e.g. when re-running one stalled part)
P=${PREFIX:-rep}   # result files: $P<seed>-* (agent + baseline), ${P}nr<seed>-* (baseline without rules)
run() {  # run <prefix> <part> <extra args...>
  local prefix=$1 part=$2; shift 2
  echo "$(date '+%F %H:%M:%S') start $prefix $part" >> "$LOG"
  local rc=0
  timeout ${PART_TIMEOUT:-1800} $PY -u -m eval.run_eval --part "$part" "$@" >> "$LOG" 2>&1 || rc=$?
  if [ "$rc" -eq 0 ]; then
    (cd eval/results && for f in 2026*-$part.*; do mv "$f" "$prefix-$f"; done)
    echo "$(date '+%F %H:%M:%S') done  $prefix $part" >> "$LOG"
  else
    echo "$(date '+%F %H:%M:%S') FAILED or TIMED OUT $prefix $part (exit $rc; 124 = timed out)" >> "$LOG"
    rm -f eval/results/2026*-$part.*
  fi
}
for seed in "$@"; do
  export BANK_TEMPERATURE=${BANK_TEMPERATURE:-0.1} BANK_SEED=$seed
  for part in $PARTS $EXTRA; do BANK_BASELINE_RULES=1 run "$P$seed" "$part"; done
  [ "$NR" = 1 ] && for part in $PARTS; do BANK_BASELINE_RULES=0 run "${P}nr$seed" "$part" --skip-agent; done
done
echo "$(date '+%F %H:%M:%S') ALL DONE" >> "$LOG"
