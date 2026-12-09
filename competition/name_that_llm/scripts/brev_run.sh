#!/usr/bin/env bash
# Name that LLM, Brev run (9 Dec 2026): on one H100 VM, for each Ministral variant, Halo LoRA SFT then label-ranking
# eval, one after another, in Halo's hopper image. ~/ntl on the VM is mounted as /mnt/halo (same paths as Modal).
#   nohup bash ~/ntl/scripts/brev_run.sh > ~/ntl/logs/brev_run.log 2>&1 &
# Order: 8B 5 epochs (known to work), 14B, 8B Base (riskiest: forced chat template). Each model is ranked right
# after its training, so partial results survive if the 2.5 h hard delete comes first.
set -u
IMG=public.ecr.aws/whitecircle/halo:hopper-1.3.0
W=$HOME/ntl
mkdir -p "$W"/{hf,tmp,checkpoints,logs,rank}
DOCKER="docker"; docker info >/dev/null 2>&1 || DOCKER="sudo docker"
echo "start $(date -u +%H:%M:%S) UTC"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$DOCKER pull -q $IMG || { echo "pull failed"; exit 1; }
echo "image pulled $(date -u +%H:%M:%S)"

drun() {  # run a command in Halo's image with the GPU and the work dir
  $DOCKER run --rm --gpus all --ipc=host --shm-size=16g -v "$W":/mnt/halo -w /workspace \
    -e PYTHONPATH=/workspace -e HF_HOME=/mnt/halo/hf -e HF_DATASETS_CACHE=/mnt/halo/hf/datasets \
    -e TMPDIR=/mnt/halo/tmp -e HALO_DATA_ROOT=/mnt/halo -e HALO_IN_CONTAINER=1 -e HF_XET_HIGH_PERFORMANCE=1 \
    -e TOKENIZERS_PARALLELISM=false -e CUDA_DEVICE_MAX_CONNECTIONS=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $IMG "$@"
}

for spec in "ministral3_8b_5ep ntl-sft-ministral8b-5ep --skip_raw" \
            "ministral3_14b ntl-sft-ministral14b" \
            "ministral3_8b_base ntl-sft-ministral8b-base"; do
  set -- $spec; key=$1; run=$2; extra=${3:-}
  echo "== $key: train $(date -u +%H:%M:%S)"
  drun halo launch sft /mnt/halo/configs/$run.yaml > "$W/logs/train_$key.log" 2>&1
  echo "   train exit $? $(date -u +%H:%M:%S); $(grep -o "'train_runtime': '[0-9.]*'" "$W/logs/train_$key.log" | tail -1)"
  echo "== $key: rank $(date -u +%H:%M:%S)"
  drun python3 /mnt/halo/scripts/brev_rank.py --key $key $extra > "$W/logs/rank_$key.log" 2>&1
  echo "   rank exit $? $(date -u +%H:%M:%S); $(tail -1 "$W/logs/rank_$key.log" | cut -c1-200)"
done
echo "ALL DONE $(date -u +%H:%M:%S)"
