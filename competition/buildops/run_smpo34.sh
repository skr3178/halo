#!/bin/bash
# 8 Dec: merge v8 on Modal, then SMPO v3 (beta 5) + v4 (beta 2.5) from merged v8 in parallel, then fetch results.
H=/media/skr/storage/kaggle/halo; cd $H
set -a; . ./.env >/dev/null 2>&1; set +a
M="env MODAL_IMAGE_BUILDER_VERSION=2025.06 $HOME/.local/bin/modal run buildops/modal_train.py"
echo "== $(date) merge v8"
$M --method run --name merge-v8 --config "merge-peft-adapters -- --adapter_dir /mnt/halo/checkpoints/buildops-sft-v8/checkpoint-764 --output_dir /mnt/halo/checkpoints/buildops-v8-merged --streaming --base_revision dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f" 2>&1 | grep -v -i warn | tail -n 5
echo "== $(date) SMPO v3 + v4"
$M --method smpo --config scratch/configs/buildops-smpo-v3-modal.yaml --name smpo-v3 --upload scratch/buildops_data/sft/pairs_v2.jsonl > buildops/runs/smpo_v3.log 2>&1 &
sleep 60
$M --method smpo --config scratch/configs/buildops-smpo-v4-modal.yaml --name smpo-v4 > buildops/runs/smpo_v4.log 2>&1 &
wait
tail -n 3 buildops/runs/smpo_v3.log buildops/runs/smpo_v4.log
echo "== $(date) fetch"
for d in buildops-smpo-v3 buildops-smpo-v4 buildops-v8-merged; do
  $HOME/.local/bin/modal volume get buildops-halo /checkpoints/$d scratch/modal_ckpt/checkpoints/ --force 2>&1 | tail -n 1
done
echo "== $(date) all done"
