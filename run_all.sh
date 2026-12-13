#!/usr/bin/env bash
# Reproduce the main comparison with one command.
#
#   bash run_all.sh           full run: split -> features -> tuning (30 trials x 3 methods)
#                             -> top-3 re-check -> freeze -> February evaluation -> analysis
#                             (about 4-5 hours on an 8-core laptop CPU)
#   bash run_all.sh --quick   reuse the committed frozen settings (results/frozen_config.json)
#                             and run only split -> features -> February evaluation -> analysis
#                             (about 1 hour)
#
# Everything is written to a NEW folder, runs/<date-time>/ (data split, results, figures), so the
# committed results in results/ and their hold-out access log are never changed.
# Needs: Python 3.14 with `pip install -r requirements.lock`, and the UNSW-NB15 "CSV Files" folder
# at the place set as csv_dir in config.yaml (default ../../2_Dataset/CSV Files).
set -euo pipefail
cd "$(dirname "$0")"

MODE=full
[[ "${1:-}" == "--quick" ]] && MODE=quick
PY="${PYTHON:-python}"
export IDS_RUN_DIR="$PWD/runs/$(date +%Y%m%d-%H%M%S)"
R="$IDS_RUN_DIR/results"
mkdir -p "$R" "$IDS_RUN_DIR/figures" "$IDS_RUN_DIR/logs"
L="$IDS_RUN_DIR/logs"
echo "Run folder: $IDS_RUN_DIR (mode: $MODE)"

step() { echo; echo "== $(date '+%I:%M %p')  $*"; }

step "0/7 tests"
"$PY" -m pytest -q tests

step "1/7 split January (development) and February (hold-out, locked read-only)"
"$PY" -u src/split_tracks.py | tee "$L/split.log"

step "2/7 grouped train/validation split of January and feature selection"
"$PY" -u src/prepare_dev.py | tee "$L/prepare.log"

if [[ "$MODE" == full ]]; then
  step "3/7 tuning: 30 random trials per method, S1/S2/S3 in parallel"
  for m in S1 S2 S3; do
    "$PY" -u src/tune.py --out "$R" --trials 30 --method "$m" > "$L/tune_$m.log" 2>&1 &
  done
  wait
  step "4/7 re-check the 3 best settings per method with seeds 1 and 2"
  for m in S1 S2 S3; do
    "$PY" -u src/recheck.py --method "$m" > "$L/recheck_$m.log" 2>&1 &
  done
  wait
  step "5/7 freeze the settings (best mean over seeds 0-2)"
  "$PY" -u src/select_config.py | tee "$L/select.log"
else
  step "3-5/7 --quick: copy the committed frozen settings and tuning summaries"
  cp results/frozen_config.json results/tuning_summary.csv results/recheck_summary.csv "$R/"
fi

step "6/7 February hold-out: all methods x 10 seeds (3 processes, 3 threads each)"
"$PY" -u src/evaluate_final.py --variants S1 S2 --random-cv-check > "$L/final_main.log" 2>&1 &
"$PY" -u src/evaluate_final.py --worker --variants S2+I1 S2+I2 > "$L/final_w1.log" 2>&1 &
"$PY" -u src/evaluate_final.py --worker --variants S3 S3-noTTL > "$L/final_w2.log" 2>&1 &
wait

step "7/7 tables and figures"
"$PY" -u src/analyze.py | tee "$L/analyze.log"
"$PY" scripts/plot_tuning.py

echo
echo "Done. Main table: $R/analysis/main_results.csv"
echo "H1 test:         $R/analysis/h1_test.json"
echo "Figures:         $IDS_RUN_DIR/figures/"
echo "Compare with the committed results in results/analysis/."
