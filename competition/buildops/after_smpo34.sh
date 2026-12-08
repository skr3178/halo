#!/bin/bash
# 8 Dec: dev evals for SMPO v3/v4 (from merged v8). Server: merged v8 + four LoRAs (epoch 1 and 2 of each run).
# Greedy (the safety claim) and sampled at 0.6 (judge_eval's default), single answer.
set -uo pipefail
H=/media/skr/storage/kaggle/halo; S=$H/scratch; B=$H/buildops; SK=/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit
IMG=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
COMMON="--port 8011 --max-model-len 8192 --max-num-seqs 64 --gpu-memory-utilization 0.85 --trust-remote-code \
  --mamba_ssm_cache_dtype float32 --enable-lora --max-lora-rank 16 --max-loras 4 --reasoning-parser nemotron_v3 \
  --no-enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder"
dev() {  # dev <model> <tag> [eval_plans args]
  local m=$1 tag=$2; shift 2
  (cd $SK && PYTHONPATH=$B .venv/bin/python $B/eval_plans.py --split dev --model $m --seed 0 --sim-workers 12 "$@" \
     --out $B/runs/eval/${m}_${tag}_dev 2>&1 | grep -v -i warn | tail -n 1 | cut -c1-260 | sed "s/^/$m $tag: /")
}
until grep -q "all done" $B/runs/run_smpo34.log; do sleep 30; done
ck() { find $S/modal_ckpt -maxdepth 3 -type d -path "*$1/checkpoint-*" | sort -t- -k3 -n; }
V8M=$(find $S/modal_ckpt -maxdepth 2 -type d -name buildops-v8-merged | head -n 1)
mapfile -t C3 < <(ck buildops-smpo-v3); mapfile -t C4 < <(ck buildops-smpo-v4)
echo "== $(date) v8m=$V8M smpo3=${C3[*]} smpo4=${C4[*]}"
[ -n "$V8M" ] && [ ${#C3[@]} -ge 2 ] && [ ${#C4[@]} -ge 2 ] || { echo "missing checkpoints"; exit 1; }
cp $S/judge_checkout/server_args.txt $S/judge_checkout/server_args_v7m_smpo12.txt 2>/dev/null
ARGS="$V8M --served-model-name v8m --lora-modules smpo3e1=${C3[0]} smpo3e2=${C3[1]} smpo4e1=${C4[0]} smpo4e2=${C4[1]} $COMMON"
echo "$ARGS" > $S/judge_checkout/server_args.txt
docker rm -f buildops-vllm >/dev/null 2>&1
docker run -d --name buildops-vllm --gpus all --ipc=host --network host -v $S:$S -e HF_HOME=$S/hf -e HF_HUB_OFFLINE=1 $IMG $ARGS >/dev/null
until curl -sf localhost:8011/v1/models >/dev/null; do
  docker ps --format '{{.Names}}' | grep -q buildops-vllm || { docker logs buildops-vllm 2>&1 | tail -n 20; exit 1; }; sleep 5; done
echo "== $(date) serving: $(curl -s localhost:8011/v1/models | python3 -c 'import sys,json; print([m["id"] for m in json.load(sys.stdin)["data"]])')"
for m in v8m smpo3e1 smpo3e2 smpo4e1 smpo4e2; do dev $m greedy --temperature 0 --top-p 1; done
echo "== $(date) greedy done"
for m in smpo3e1 smpo3e2 smpo4e1 smpo4e2; do dev $m t06; done
echo "== $(date) all done"
