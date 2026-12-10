#!/usr/bin/env bash
# Halo Matbench entry, Brev run (9-10 Dec 2026), one H100 VM, Halo 1.3.0 images. ~/mb on the VM is /mnt/halo inside
# both containers (same paths as the Modal runs).   nohup bash ~/mb/scripts/brev_mb_run.sh > ~/mb/logs/run.log 2>&1 &
# Order (each stage keeps its results if a later one fails):
#   1. base model, harmony server: replay answers for training, Halo-style reasoning-low eval, general check
#   2. base model, training template: band-gap / metal / fresh / blind prompts, 3 runs (step 1 + Halo baseline)
#   3. shipped Matbench model (formula only, from HF): formula-only fresh + blind prompts, 3 runs (step 1)
#   4. assemble v3 training file (task rows + replay), 5. train v3 (2 epochs)
#   6. each epoch: prompt evals x3 (training template) + general check (harmony)
#   7. pick the epoch by mean validation band-gap MAE (rule fixed before the run), upload it to a PRIVATE HF repo
set -u
W=$HOME/mb
TRAIN_IMG=public.ecr.aws/whitecircle/halo:hopper-1.3.0
VLLM_IMG=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
BASE=unsloth/gpt-oss-20b-BF16
SHIPPED=sangramrout/gpt-oss-20b-Matbench-kNN
HF_REPO=sangramrout/gpt-oss-20b-Halo-BandGap
mkdir -p "$W"/{hf,tmp,checkpoints,logs,out}
DOCKER="docker"; docker info >/dev/null 2>&1 || DOCKER="sudo docker"
ts() { date -u +%H:%M:%S; }
echo "start $(ts) UTC"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h "$HOME" | tail -1

drun() {  # $1 = image, rest = command; GPU, work dir, HF cache (token file in it) and Halo's env
  local img=$1; shift
  local ep=""; [ "$img" = "$VLLM_IMG" ] && ep='--entrypoint='  # vLLM image: no "vllm serve" entrypoint
  $DOCKER run --rm --gpus all --ipc=host --shm-size=16g -v "$W":/mnt/halo -w /workspace $ep \
    -e PYTHONPATH=/workspace -e HF_HOME=/mnt/halo/hf -e HF_DATASETS_CACHE=/mnt/halo/hf/datasets \
    -e TMPDIR=/mnt/halo/tmp -e HALO_DATA_ROOT=/mnt/halo -e HALO_IN_CONTAINER=1 -e HF_XET_HIGH_PERFORMANCE=1 \
    -e TOKENIZERS_PARALLELISM=false -e CUDA_DEVICE_MAX_CONNECTIONS=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$img" "$@"
}
ev() { drun $VLLM_IMG python3 /mnt/halo/scripts/vm_eval.py "$@"; }

pull() {  # public ECR throttles anonymous pulls per IP ("toomanyrequests"): retry with backoff, ~25 min in all
  for w in 30 60 90 120 180 240 300 300 300; do $DOCKER pull -q "$1" && return 0; echo "pull retry in ${w}s $(ts)"; sleep $w; done
  $DOCKER pull -q "$1"; }
pull $VLLM_IMG && pull $TRAIN_IMG || { echo "pull failed"; exit 1; }
echo "images pulled $(ts)"
dl() { drun $VLLM_IMG python3 -c "import sys; from huggingface_hub import snapshot_download as s; \
print(s(sys.argv[1], ignore_patterns=['original/*', 'metal/*', 'resume_adapter/*']))" "$1"; }
dl $BASE > "$W/logs/dl_base.log" 2>&1; echo "base dl exit $? $(ts)"
dl $SHIPPED > "$W/logs/dl_shipped.log" 2>&1; echo "shipped dl exit $? $(ts)"

P=/mnt/halo/prompts
echo "== 1 base harmony $(ts)"
ev --model $BASE --serve harmony --replay /mnt/halo/data/replay_prompts.jsonl /mnt/halo/out/replay/answers.jsonl \
   --eval base_v3h=$P/sft_v3h --general base --log /mnt/halo/logs/vllm_base_h.log > "$W/logs/e1_base_h.log" 2>&1
echo "   exit $? $(ts); $(grep -h "replay:" "$W/logs/e1_base_h.log" | tail -1)"
echo "== 2 base mt $(ts)"
ev --model $BASE --serve mt --eval base_v3=$P/sft_v3 base_fo=$P/sft_fo --runs 3 \
   --log /mnt/halo/logs/vllm_base_mt.log > "$W/logs/e2_base_mt.log" 2>&1; echo "   exit $? $(ts)"
echo "== 3 shipped mt $(ts)"
ev --model $SHIPPED --serve mt --eval ship_fo=$P/sft_fo --runs 3 \
   --log /mnt/halo/logs/vllm_ship.log > "$W/logs/e3_ship.log" 2>&1; echo "   exit $? $(ts)"
echo "STEP1 DONE $(ts)"

echo "== 4 assemble $(ts)"
SNAP=$(ls -d "$W"/hf/hub/models--unsloth--gpt-oss-20b-BF16/snapshots/* | head -1 | sed "s|$W|/mnt/halo|")
drun $TRAIN_IMG python3 /mnt/halo/scripts/assemble_v3.py /mnt/halo/data/matbench_sft_v3_task.jsonl \
   /mnt/halo/out/replay/answers.jsonl "$SNAP" /mnt/halo/data/matbench_sft_v3_train.jsonl > "$W/logs/assemble.log" 2>&1
echo "   exit $? $(ts); $(tail -1 "$W/logs/assemble.log" | cut -c1-300)"
[ -s "$W/data/matbench_sft_v3_train.jsonl" ] || { echo "no training file"; echo "ALL DONE (no training) $(ts)"; exit 1; }

echo "== 5 train $(ts)"
drun $TRAIN_IMG halo launch sft /mnt/halo/configs/matbench-gptoss-sft-v3.yaml > "$W/logs/train_v3.log" 2>&1
echo "   train exit $? $(ts); $(grep -o "'train_runtime': '[0-9.]*'" "$W/logs/train_v3.log" | tail -1)"
ls -d "$W"/checkpoints/matbench-gptoss-sft-v3/checkpoint-* >/dev/null 2>&1 || { echo "TRAIN FAILED $(ts) (VM kept for a fix)"; exit 1; }

i=1
for c in $(ls -d "$W"/checkpoints/matbench-gptoss-sft-v3/checkpoint-* 2>/dev/null | awk -F"checkpoint-" "{print \$NF, \$0}" | sort -n | cut -d" " -f2); do
  ck=$(echo "$c" | sed "s|$W|/mnt/halo|")
  echo "== 6 epoch $i ($(basename $c)) mt $(ts)"
  ev --model $ck --serve mt --eval v3e$i=$P/sft_v3 --runs 3 --log /mnt/halo/logs/vllm_v3e$i.log \
     > "$W/logs/e6_v3e${i}_mt.log" 2>&1; echo "   exit $? $(ts)"
  echo "== 6 epoch $i general $(ts)"
  ev --model $ck --serve harmony --eval v3e${i}h=$P/sft_v3h --general v3e$i --log /mnt/halo/logs/vllm_v3e${i}_h.log \
     > "$W/logs/e6_v3e${i}_h.log" 2>&1; echo "   exit $? $(ts)"
  i=$((i+1))
done

echo "== 7 pick + upload $(ts)"
drun $VLLM_IMG python3 /mnt/halo/scripts/pick_upload.py "$HF_REPO" > "$W/logs/pick_upload.log" 2>&1
echo "   exit $? $(ts); $(tail -2 "$W/logs/pick_upload.log" | cut -c1-300)"
cd "$W" && tar czf "$HOME/mb_out.tgz" out logs data/matbench_sft_v3_train.jsonl data/matbench_sft_v3_train.manifest.json \
   $(ls -d checkpoints/*/checkpoint-*/resume_adapter checkpoints/*/checkpoint-*/*.json 2>/dev/null) 2>/dev/null
echo "ALL DONE $(ts)"
