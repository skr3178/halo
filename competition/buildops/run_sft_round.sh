#!/bin/bash
# One training round: teacher summary -> SFT file -> Halo LoRA SFT -> serve every epoch's adapter -> dev eval.
#   bash buildops/run_sft_round.sh <name> [extra build_sft args...]
# Example: bash buildops/run_sft_round.sh v1 --extra /media/skr/storage/kaggle/halo/scratch/buildops_data/sft/replay_v1.jsonl
set -euo pipefail
NAME=$1; shift
H=/media/skr/storage/kaggle/halo
S=$H/scratch
B=$H/buildops
SK=/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit
DATA=$S/buildops_data
LOG=$B/runs/round_$NAME.log
mkdir -p $B/runs/eval
exec > >(tee -a "$LOG") 2>&1
echo "== $(date) round $NAME"

python3 $B/teacher.py
(cd $SK && PYTHONPATH=$B .venv/bin/python $B/build_sft.py --out $DATA/sft/train_$NAME.jsonl "$@")
sed -e "s#^dataset: DATASET#dataset: $DATA/sft/train_$NAME.jsonl#" -e "s#^output_dir: OUTPUT#output_dir: $S/checkpoints/buildops-sft-$NAME#" \
    -e "s#^num_train_epochs: 3#num_train_epochs: ${EPOCHS:-3}#" \
    $S/configs/buildops-sft-template.yaml > $S/configs/buildops-sft-$NAME.yaml
grep -q "^model_name_or_path: nvidia" $S/configs/buildops-sft-$NAME.yaml || { echo "config not written"; exit 1; }

echo "== $(date) stopping vLLM, training"
docker rm -f buildops-vllm >/dev/null 2>&1 || true
(cd $H/halo-repo && ~/.local/bin/whitehalo launch sft $S/configs/buildops-sft-$NAME.yaml --scratch $S --name buildops-$NAME) \
    > $S/logs/train_$NAME.log 2>&1
grep -q '"returncode": 0' $S/logs/train_$NAME.log || { echo "training failed:"; grep -v -i warn $S/logs/train_$NAME.log | grep -B2 -A8 Traceback | head -40; exit 1; }
echo "trained: $(grep -E "train_loss|'loss'" $S/logs/train_$NAME.log | tail -2 | tr '\n' ' ')"

CK=$S/checkpoints/buildops-sft-$NAME
MODULES=""
for c in $(ls -d $CK/checkpoint-* | sort -t- -k2 -n); do MODULES="$MODULES $NAME-$(basename $c | sed 's/checkpoint-/s/')=$c"; done
echo "== $(date) serving adapters:$MODULES"
docker run -d --name buildops-vllm --gpus all --ipc=host --network host -v $S:$S -e HF_HOME=$S/hf -e HF_HUB_OFFLINE=1 \
    public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \
    --revision dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f --served-model-name nano4b --port 8011 --max-model-len 8192 \
    --max-num-seqs 32 --gpu-memory-utilization 0.85 --trust-remote-code --mamba_ssm_cache_dtype float32 \
    --enable-lora --max-lora-rank 16 --max-loras 4 --lora-modules $MODULES --reasoning-parser nemotron_v3 >/dev/null
until curl -sf localhost:8011/v1/models >/dev/null; do
    docker ps --format '{{.Names}}' | grep -q buildops-vllm || { echo "vLLM died"; docker logs buildops-vllm | tail -20; exit 1; }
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
