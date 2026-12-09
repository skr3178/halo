#!/bin/bash
# 8 Dec 23:30 (user go): step A merge SMPO v2; then B blends + expert-iteration sampling in parallel; then C evals.
H=/media/skr/storage/kaggle/halo; cd $H
set -a; . ./.env >/dev/null 2>&1; set +a
export MODAL_IMAGE_BUILDER_VERSION=2025.06
MODAL=$HOME/.local/bin/modal
T="$MODAL run buildops/modal_train.py --method run"
echo "== $(date) A: merge SMPO v2"
$MODAL run buildops/modal_lora_merge.py --base /mnt/halo/checkpoints/buildops-v7m-merged --adapter /mnt/halo/checkpoints/buildops-smpo-v2/checkpoint-278 --out /mnt/halo/checkpoints/buildops-smpo2-merged 2>&1 | tail -n 3
$MODAL volume ls buildops-halo /checkpoints/buildops-smpo2-merged | grep -q lora_merge.json || { echo "merge A failed"; exit 1; }
echo "== $(date) B: blends + EI sampling"
$MODAL run buildops/modal_lora_merge.py --blend-a /mnt/halo/checkpoints/buildops-smpo2-merged --blend-b /mnt/halo/hf/hub/models--nvidia--NVIDIA-Nemotron-3-Nano-4B-BF16/snapshots/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f --w 0.9 --out /mnt/halo/checkpoints/buildops-blend90 > buildops/runs/ei1/blend90.log 2>&1 &
$MODAL run buildops/modal_lora_merge.py --blend-a /mnt/halo/checkpoints/buildops-smpo2-merged --blend-b /mnt/halo/hf/hub/models--nvidia--NVIDIA-Nemotron-3-Nano-4B-BF16/snapshots/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f --w 0.8 --out /mnt/halo/checkpoints/buildops-blend80 > buildops/runs/ei1/blend80.log 2>&1 &
$MODAL run buildops/modal_sample.py --model /mnt/halo/checkpoints/buildops-smpo2-merged --prompts buildops/runs/ei1/prompts.jsonl --out buildops/runs/ei1/replies.jsonl --n 8 --temperature 0.8 > buildops/runs/ei1/sample.log 2>&1 &
SP=$!
wait %1 %2
tail -n 3 buildops/runs/ei1/blend90.log buildops/runs/ei1/blend80.log
echo "== $(date) C: evals"
$MODAL run buildops/modal_eval4b.py --spec buildops/runs/eval4b_c.json > buildops/runs/ei1/eval_c.log 2>&1 &
wait $SP; echo "== $(date) sampling finished"; tail -n 2 buildops/runs/ei1/sample.log
wait; echo "== $(date) evals finished"; tail -n 25 buildops/runs/ei1/eval_c.log
echo "== $(date) stage 1 done"
