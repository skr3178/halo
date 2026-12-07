#!/bin/bash
# v7 follow-up: wait for both v7 runs (Modal and local), serve them with v6, score on dev, general and tool checks.
set -uo pipefail
H=/media/skr/storage/kaggle/halo; S=$H/scratch; B=$H/buildops; SK=/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit
until grep -q "^exit [0-9]* after" $S/logs/train_v7m.log 2>/dev/null || ! pgrep -f "modal_train.py --method sft --config scratch/configs/buildops-sft-v7-modal" >/dev/null; do sleep 30; done
echo "== $(date) Modal run ended: $(grep '^exit' $S/logs/train_v7m.log)"
# Two runs of v7 on the same data (Modal B200 bs8, local bs1 x ga8): both are evaluated, which also measures
# how much a retrain of the same recipe moves the scores (the judges retrain the top entries).
MK=""
if grep -q "^exit 0 after" $S/logs/train_v7m.log; then
  ~/.local/bin/modal volume get --force buildops-halo /checkpoints/buildops-sft-v7m $S/modal_ckpt/ >/dev/null && MK=$S/modal_ckpt/buildops-sft-v7m
else
  echo "Modal run failed:"; tail -n 15 $S/logs/train_v7m.log
fi
while docker ps --format '{{.Names}}' | grep -qx buildops-v7; do sleep 30; done
echo "== $(date) local run ended"
LK=$S/checkpoints/buildops-sft-v7
MODULES="v6-s758=$S/modal_ckpt/buildops-sft-v6/checkpoint-758"; MODELS=""
for pair in "v7m:$MK" "v7l:$LK"; do
  tag=${pair%%:*}; dir=${pair#*:}
  [ -n "$dir" ] || continue
  last=$(ls -d $dir/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -n 1)
  [ -n "$last" ] && [ -f $last/adapter_model.safetensors ] || { echo "no adapter for $tag in $dir"; continue; }
  MODULES="$MODULES $tag=$last"; MODELS="$MODELS $tag"; echo "$tag: $last"
done
[ -n "$MODELS" ] || exit 1
docker rm -f buildops-vllm >/dev/null 2>&1
docker run -d --name buildops-vllm --gpus all --ipc=host --network host -v $S:$S -e HF_HOME=$S/hf -e HF_HUB_OFFLINE=1 \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --revision dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f \
  --served-model-name nano4b --port 8011 --max-model-len 8192 --max-num-seqs 64 --gpu-memory-utilization 0.85 --trust-remote-code \
  --mamba_ssm_cache_dtype float32 --enable-lora --max-lora-rank 16 --max-loras 4 \
  --lora-modules $MODULES \
  --reasoning-parser nemotron_v3 --enable-auto-tool-choice --tool-call-parser qwen3_coder >/dev/null
until curl -sf localhost:8011/v1/models >/dev/null; do docker ps --format '{{.Names}}' | grep -q buildops-vllm || { docker logs buildops-vllm | tail -n 20; exit 1; }; sleep 5; done
echo "== $(date) serving"
cd $H && python3 -I buildops/general_check.py --models $MODELS --out buildops/runs/general/v7 2>&1 | tail -n 4
for m in $MODELS; do
  (cd $SK && PYTHONPATH=$B .venv/bin/python $B/eval_plans.py --split dev --model $m --seed 0 --temperature 0 --top-p 1 --sim-workers 12 \
     --out $B/runs/eval/${m}_greedy_dev 2>&1 | grep -v -i warn | tail -n 1)
done
for m in $MODELS; do
  (cd $SK && PYTHONPATH=$B .venv/bin/python $B/eval_plans.py --split dev --model $m --seed 0 --candidates 4 --sim-workers 12 \
     --out $B/runs/eval/${m}_k4_dev 2>&1 | grep -v -i warn | tail -n 1)
done
cd $H && python3 -I buildops/tool_check.py --models $MODELS 2>&1 | tail -n 4
echo "== $(date) v7 done"
