#!/bin/bash
# Finish the v7 round after the session that launched it died: wait for training, serve, score on dev, general check.
set -uo pipefail
H=/media/skr/storage/kaggle/halo; S=$H/scratch; B=$H/buildops; SK=/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit
CK=$S/checkpoints/buildops-sft-v7
while docker ps --format '{{.Names}}' | grep -qx buildops-v7; do sleep 30; done
echo "== $(date) training container gone"
ls $CK
[ -f $CK/checkpoint-764/adapter_model.safetensors ] || { echo "no final adapter; last log lines:"; tail -n 20 $S/logs/train_v7.log; exit 1; }
docker rm -f buildops-vllm >/dev/null 2>&1
docker run -d --name buildops-vllm --gpus all --ipc=host --network host -v $S:$S -e HF_HOME=$S/hf -e HF_HUB_OFFLINE=1 \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --revision dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f \
  --served-model-name nano4b --port 8011 --max-model-len 8192 --max-num-seqs 64 --gpu-memory-utilization 0.85 --trust-remote-code \
  --mamba_ssm_cache_dtype float32 --enable-lora --max-lora-rank 16 --max-loras 4 \
  --lora-modules v7-s764=$CK/checkpoint-764 v7-s382=$CK/checkpoint-382 v6-s758=$S/modal_ckpt/buildops-sft-v6/checkpoint-758 \
  --reasoning-parser nemotron_v3 --enable-auto-tool-choice --tool-call-parser qwen3_coder >/dev/null
until curl -sf localhost:8011/v1/models >/dev/null; do docker ps --format '{{.Names}}' | grep -q buildops-vllm || { docker logs buildops-vllm | tail -n 20; exit 1; }; sleep 5; done
echo "== $(date) serving"
cd $H && python3 -I buildops/general_check.py --models v7-s764 --out buildops/runs/general/v7 2>&1 | tail -n 2
for m in v7-s764 v7-s382; do
  (cd $SK && PYTHONPATH=$B .venv/bin/python $B/eval_plans.py --split dev --model $m --seed 0 --temperature 0 --top-p 1 --sim-workers 12 \
     --out $B/runs/eval/${m}_greedy_dev 2>&1 | grep -v -i warn | tail -n 1)
done
(cd $SK && PYTHONPATH=$B .venv/bin/python $B/eval_plans.py --split dev --model v7-s764 --seed 0 --candidates 4 --sim-workers 12 \
   --out $B/runs/eval/v7-s764_k4_dev 2>&1 | grep -v -i warn | tail -n 1)
cd $H && python3 -I buildops/tool_check.py --models v7-s764 2>&1 | tail -n 2
echo "== $(date) v7 done"
