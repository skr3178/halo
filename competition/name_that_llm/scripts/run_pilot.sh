#!/usr/bin/env bash
# Name that LLM pilot on Modal (Halo). Paid: train (~$1.5-3, cap ~$5) then eval (~$0.5, cap ~$1).
set -euo pipefail
cd /media/skr/storage/kaggle/halo/ntl_pilot
export MODAL_IMAGE_BUILDER_VERSION=2025.06
case "${1:-}" in
  train) modal run scripts/modal_train.py --method sft --config configs/ntl-sft-q1.yaml --name ntl-sft-q1 \
           --upload data/train_sft.jsonl 2>&1 | tee runs/train_q1.log ;;
  eval)  modal run scripts/modal_eval.py --run ntl-sft-q1 2>&1 | tee runs/eval_q1.log ;;
  score) uv run --quiet --with scikit-learn --with pandas python -I scripts/score.py . ntl-sft-q1 ;;
  *) echo "usage: run.sh train|eval|score"; exit 1 ;;
esac
