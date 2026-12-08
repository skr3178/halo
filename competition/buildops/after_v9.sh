#!/bin/bash
# 8 Dec: v9 dev eval (base + v9 LoRA), after the SMPO v3/v4 evals free the server.
set -uo pipefail
H=/media/skr/storage/kaggle/halo; S=$H/scratch; B=$H/buildops; SK=/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit
IMG=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
COMMON="--port 8011 --max-model-len 8192 --max-num-seqs 64 --gpu-memory-utilization 0.85 --trust-remote-code \
  --mamba_ssm_cache_dtype float32 --enable-lora --max-lora-rank 16 --max-loras 4 --reasoning-parser nemotron_v3 \
  --no-enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder"
cd $H; set -a; . ./.env >/dev/null 2>&1; set +a
~/.local/bin/modal volume get --force buildops-halo /checkpoints/buildops-sft-v9 $S/modal_ckpt/ >/dev/null 2>&1
V9=$(ls -d $S/modal_ckpt/buildops-sft-v9/checkpoint-* | sort -t- -k2 -n | tail -n 1)
[ -f $V9/adapter_model.safetensors ] || { echo "no v9 adapter"; exit 1; }
until grep -q "all done\|missing checkpoints" $B/runs/after_smpo34.log 2>/dev/null; do sleep 30; done
echo "== $(date) v9=$V9"
docker rm -f buildops-vllm >/dev/null 2>&1
docker run -d --name buildops-vllm --gpus all --ipc=host --network host -v $S:$S -e HF_HOME=$S/hf -e HF_HUB_OFFLINE=1 $IMG \
  nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --revision dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f --served-model-name nano4b \
  --lora-modules v9=$V9 $COMMON >/dev/null
until curl -sf localhost:8011/v1/models >/dev/null; do
  docker ps --format '{{.Names}}' | grep -q buildops-vllm || { docker logs buildops-vllm 2>&1 | tail -n 20; exit 1; }; sleep 5; done
for tag in greedy t06; do
  extra=""; [ $tag = greedy ] && extra="--temperature 0 --top-p 1"
  (cd $SK && PYTHONPATH=$B .venv/bin/python $B/eval_plans.py --split dev --model v9 --seed 0 --sim-workers 12 $extra \
     --out $B/runs/eval/v9_${tag}_dev 2>&1 | grep -v -i warn | tail -n 1 | cut -c1-260 | sed "s/^/v9 $tag: /")
done
echo "== $(date) all done"
