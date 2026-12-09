#!/bin/bash
# 9 Dec: offline GRPO pilot on Modal: train (B200), merge (CPU, modal_lora_merge.py), dev greedy eval (L40S).
set -uo pipefail
H=/media/skr/storage/kaggle/halo; cd $H
set -a; . ./.env >/dev/null 2>&1; set +a
export MODAL_IMAGE_BUILDER_VERSION=2025.06
MODAL=$HOME/.local/bin/modal; R=buildops/runs/grpo_pilot; mkdir -p $R
echo "== $(date) offline GRPO pilot on B200"
$MODAL run buildops/modal_train.py --method grpo/offline --config scratch/configs/buildops-grpo-pilot-modal.yaml --name grpo-pilot --upload scratch/buildops_data/grpo/pilot_ei1_400.jsonl > $R/train.log 2>&1
grep -q "^exit 0 after" $R/train.log || { echo "training failed"; grep -v -i warn $R/train.log | tail -30; exit 1; }
grep -E "'loss'|train_loss|reward|advantage" $R/train.log | tail -6 | cut -c1-300
CK=$($MODAL volume ls buildops-halo /checkpoints/buildops-grpo-pilot | grep -o "checkpoint-[0-9]*" | sort -t- -k2 -n | tail -1)
echo "== $(date) merge $CK"
$MODAL run buildops/modal_lora_merge.py --base /mnt/halo/checkpoints/buildops-smpo2-merged --adapter /mnt/halo/checkpoints/buildops-grpo-pilot/$CK --out /mnt/halo/checkpoints/buildops-grpo-pilot-merged 2>&1 | tail -n 2
$MODAL volume ls buildops-halo /checkpoints/buildops-grpo-pilot-merged | grep -q lora_merge.json || { echo "merge failed"; exit 1; }
echo "== $(date) dev greedy eval"
$MODAL run buildops/modal_eval4b.py --spec buildops/runs/eval4b_grpo_pilot.json > $R/eval.log 2>&1
grep -E "greedy|ERROR|EXCEPTION" $R/eval.log | cut -c1-300
echo "== $(date) pilot done"
