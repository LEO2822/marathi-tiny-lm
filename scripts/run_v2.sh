#!/usr/bin/env bash
# Third arm (akshara_v2) with the same budget and seed, then score all three arms.
# Run after run_all.sh; safe to rerun (training resumes from its checkpoint).
set -euo pipefail
cd "$(dirname "$0")/.."
TOKENS="${TOKENS:-3e8}"
ARMS=(bpe akshara akshara_v2)
uv run scripts/05_train.py --tok akshara_v2 --tokens "$TOKENS" --resume
uv run scripts/06_eval.py --tok akshara_v2
uv run scripts/06_eval.py --tok akshara_v2 --test test_clean
uv run scripts/10_buckets.py --tok "${ARMS[@]}" --test test_clean
uv run scripts/10_buckets.py --tok "${ARMS[@]}"
uv run scripts/07_sample.py --tok "${ARMS[@]}"
uv run scripts/07_sample.py --scaled 1000 --tok "${ARMS[@]}"
uv run scripts/09_report.py --tok "${ARMS[@]}"
echo V2_DONE
