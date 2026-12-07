#!/bin/bash
# After the v7 evals: (A) SMPO rounds 1-2 on dev (vLLM base = the merged v7m, the SMPO starting point), then
# (B) v8 (patched targets) once its Modal run ends: dev greedy + best-of-4, general check, tool check.
set -uo pipefail
H=/media/skr/storage/kaggle/halo; S=$H/scratch; B=$H/buildops; SK=/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit
IMG=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
COMMON="--port 8011 --max-model-len 8192 --max-num-seqs 64 --gpu-memory-utilization 0.85 --trust-remote-code \
  --mamba_ssm_cache_dtype float32 --enable-lora --max-lora-rank 16 --max-loras 4 --reasoning-parser nemotron_v3"

serve() {  # serve <base> <extra args...>
  docker rm -f buildops-vllm >/dev/null 2>&1
  docker run -d --name buildops-vllm --gpus all --ipc=host --network host -v $S:$S -e HF_HOME=$S/hf -e HF_HUB_OFFLINE=1 \
    $IMG "$@" $COMMON >/dev/null
  until curl -sf localhost:8011/v1/models >/dev/null; do
    docker ps --format '{{.Names}}' | grep -q buildops-vllm || { docker logs buildops-vllm 2>&1 | tail -n 20; return 1; }; sleep 5; done
  echo "== $(date) serving: $(curl -s localhost:8011/v1/models | python3 -c 'import sys,json; print([m["id"] for m in json.load(sys.stdin)["data"]])')"
}
dev() {  # dev <model> <tag> [eval_plans args]
  local m=$1 tag=$2; shift 2
  (cd $SK && PYTHONPATH=$B .venv/bin/python $B/eval_plans.py --split dev --model $m --seed 0 --sim-workers 12 "$@" \
     --out $B/runs/eval/${m}_${tag}_dev 2>&1 | grep -v -i warn | tail -n 1 | cut -c1-260 | sed "s/^/$m $tag: /")
}
last_ckpt() { ls -d $1/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -n 1; }

until grep -q "v7 done" $B/runs/after_train_v7m.log 2>/dev/null || ! pgrep -f after_train_v7m.sh >/dev/null; do sleep 30; done
echo "== $(date) v7 evals done"

# (A) SMPO
until grep -q "^exit [0-9]* after" $S/logs/train_smpo_v2.log 2>/dev/null || ! pgrep -f "smpo-v2" >/dev/null; do sleep 30; done
~/.local/bin/modal volume get --force buildops-halo /checkpoints/buildops-smpo-v2 $S/modal_ckpt/ >/dev/null 2>&1
MOD=""
for r in 1 2; do c=$(last_ckpt $S/modal_ckpt/buildops-smpo-v$r); [ -n "$c" ] && MOD="$MOD smpo$r=$c"; done
echo "SMPO adapters:$MOD"
if [ -n "$MOD" ] && serve $S/merged/buildops-v7m --served-model-name v7mmerged --lora-modules $MOD; then
  for m in $(echo $MOD | tr ' ' '\n' | cut -d= -f1); do dev $m greedy --temperature 0 --top-p 1; done
fi

# (B) v8
until grep -q "^exit [0-9]* after" $S/logs/train_v8.log 2>/dev/null || ! pgrep -f "buildops-sft-v8-modal" >/dev/null; do sleep 30; done
echo "== $(date) v8 run ended: $(grep '^exit' $S/logs/train_v8.log)"
~/.local/bin/modal volume get --force buildops-halo /checkpoints/buildops-sft-v8 $S/modal_ckpt/ >/dev/null 2>&1
V8=$(last_ckpt $S/modal_ckpt/buildops-sft-v8)
[ -n "$V8" ] && [ -f $V8/adapter_model.safetensors ] || { echo "no v8 adapter"; tail -n 15 $S/logs/train_v8.log; exit 1; }
serve nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --revision dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f --served-model-name nano4b \
  --lora-modules v8=$V8 --enable-auto-tool-choice --tool-call-parser qwen3_coder || exit 1
dev v8 greedy --temperature 0 --top-p 1
dev v8 k4 --candidates 4
cd $H && python3 -I buildops/general_check.py --models v8 --out buildops/runs/general/v8 2>&1 | tail -n 2
cd $H && python3 -I buildops/tool_check.py --models v8 2>&1 | tail -n 3
echo "== $(date) v8 done"
