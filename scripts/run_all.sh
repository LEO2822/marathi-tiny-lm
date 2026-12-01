#!/usr/bin/env bash
# Train both models (same budget), then evaluate and sample. Safe to rerun: training resumes from checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
TOKENS="${TOKENS:-3e8}"
for tok in bpe akshara; do
  uv run scripts/05_train.py --tok "$tok" --tokens "$TOKENS" --resume
done
uv run scripts/06_eval.py
uv run scripts/08_decontam.py
uv run scripts/06_eval.py --test test_clean
uv run scripts/07_sample.py
uv run scripts/09_report.py
echo ALL_DONE
