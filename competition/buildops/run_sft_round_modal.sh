#!/usr/bin/env bash
# SFT round with training on a Modal GPU (Halo's own image), serving and dev eval on the local GPU:
#   EPOCHS=2 bash buildops/run_sft_round_modal.sh <name> [build_sft args, e.g. --teacher X --extra Y --paraphrases Z]
# Same data, config and seed as run_sft_round.sh; only the batch layout differs (8 rows per device step instead of
# 1 x 8 accumulation: the same 8-row optimizer step).
set -uo pipefail
NAME=$1; shift
H=/media/skr/storage/kaggle/halo; S=$H/scratch; B=$H/buildops
SK=/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit
DATA=$S/buildops_data
LOG=$B/runs/round_$NAME.log
mkdir -p $B/runs/eval
exec > >(tee -a "$LOG") 2>&1
echo "== $(date) round $NAME (Modal ${BUILDOPS_GPU:-B200})"

(cd $SK && PYTHONPATH=$B .venv/bin/python $B/build_sft.py --out $DATA/sft/train_$NAME.jsonl "$@") || exit 1
sed -e "s#^dataset: DATASET#dataset: /mnt/halo/data/train_$NAME.jsonl#" \
    -e "s#^output_dir: OUTPUT#output_dir: /mnt/halo/checkpoints/buildops-sft-$NAME#" \
    -e "s#^num_train_epochs: 3#num_train_epochs: ${EPOCHS:-3}#" \
    -e "s#^per_device_train_batch_size: 1#per_device_train_batch_size: 8#" \
    -e "s#^gradient_accumulation_steps: 8#gradient_accumulation_steps: 1#" \
    $S/configs/buildops-sft-template.yaml > $S/configs/buildops-sft-$NAME-modal.yaml
grep -q "^model_name_or_path: nvidia" $S/configs/buildops-sft-$NAME-modal.yaml || { echo "config not written"; exit 1; }

echo "== $(date) training on Modal"
(cd $H && MODAL_IMAGE_BUILDER_VERSION=2025.06 ~/.local/bin/modal run buildops/modal_train.py --method sft \
    --config scratch/configs/buildops-sft-$NAME-modal.yaml --name sft-$NAME --upload $DATA/sft/train_$NAME.jsonl) \
    > $S/logs/train_$NAME.log 2>&1
grep -q "^exit 0 after" $S/logs/train_$NAME.log || { echo "training failed:"; grep -v -i warn $S/logs/train_$NAME.log | tail -30; exit 1; }
echo "trained: $(grep -E "train_loss" $S/logs/train_$NAME.log | tail -1 | cut -c1-200)"

CK=$S/modal_ckpt/buildops-sft-$NAME
mkdir -p $CK
~/.local/bin/modal volume get --force buildops-halo /checkpoints/buildops-sft-$NAME $S/modal_ckpt/ >/dev/null || { echo "download failed"; exit 1; }
MODULES=""
for c in $(ls -d $CK/checkpoint-* | sort -t- -k2 -n); do MODULES="$MODULES $NAME-$(basename $c | sed 's/checkpoint-/s/')=$c"; done
echo "== $(date) serving adapters:$MODULES"
docker rm -f buildops-vllm >/dev/null 2>&1 || true
docker run -d --name buildops-vllm --gpus all --ipc=host --network host -v $S:$S -e HF_HOME=$S/hf -e HF_HUB_OFFLINE=1 \
    public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --revision dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f --served-model-name nano4b --port 8011 --max-model-len 8192 \
    --max-num-seqs 32 --gpu-memory-utilization 0.85 --trust-remote-code --mamba_ssm_cache_dtype float32 \
    --enable-lora --max-lora-rank 16 --max-loras 4 --lora-modules $MODULES --reasoning-parser nemotron_v3 >/dev/null
until curl -sf localhost:8011/v1/models >/dev/null; do
    docker ps --format '{{.Names}}' | grep -q buildops-vllm || { echo "vLLM died"; docker logs buildops-vllm 2>&1 | tail -20; exit 1; }
    sleep 5
done
for m in $MODULES; do
    model=${m%%=*}
    echo "== $(date) dev eval $model"
    (cd $SK && PYTHONPATH=$B .venv/bin/python $B/eval_plans.py --split dev --model $model --seed 0 --temperature 0 --top-p 1 \
        --out $B/runs/eval/${model}_greedy_dev --sim-workers 12 2>&1 | grep -v -i warn | tail -1)
    (cd $SK && PYTHONPATH=$B .venv/bin/python $B/eval_plans.py --split dev --model $model --seed 0 \
        --out $B/runs/eval/${model}_dev_s0 --sim-workers 12 2>&1 | grep -v -i warn | tail -1)
done
echo "== $(date) round $NAME done"
