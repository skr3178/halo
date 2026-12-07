#!/usr/bin/env bash
# One offline-GRPO round on top of an SFT adapter, end to end:
#   bash buildops/run_grpo_round.sh <name> <sft adapter dir> [samples per item]
# 1. serve the SFT adapter and sample plans for every train item (no reasoning, temperature 1)
# 2. simulate the samples on Modal and build groups (own samples + teacher plans, reward = savings, unsafe -0.5)
# 3. merge the SFT adapter into the base model (Halo's merge tool)
# 4. offline GRPO with a fresh LoRA on the merged model (KL 0.05 to it)
# 5. serve the merged model with the GRPO adapters and evaluate them on dev
set -uo pipefail
NAME=$1; SFT=$2; N=${3:-8}
H=/media/skr/storage/kaggle/halo; S=$H/scratch; B=$H/buildops
SK=/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit
DATA=$S/buildops_data
LOG=$B/runs/round_$NAME.log
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
REV=dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f
mkdir -p $B/runs/eval $DATA/grpo
exec > >(tee -a "$LOG") 2>&1
echo "== $(date) GRPO round $NAME from $SFT, $N samples per item"

wait_vllm() {
    until curl -sf localhost:8011/v1/models >/dev/null; do
        docker ps --format '{{.Names}}' | grep -q buildops-vllm || { echo "vLLM died"; docker logs buildops-vllm 2>&1 | tail -20; exit 1; }
        sleep 5
    done
}

# 1. sample
SAMPLES=$B/runs/samples_$NAME.jsonl
if [ ! -s $SAMPLES ]; then
    docker rm -f buildops-vllm >/dev/null 2>&1 || true
    docker run -d --name buildops-vllm --gpus all --ipc=host --network host -v $S:$S -e HF_HOME=$S/hf -e HF_HUB_OFFLINE=1 \
        $VLLM_IMAGE nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --revision $REV --served-model-name nano4b --port 8011 \
        --max-model-len 8192 --max-num-seqs 64 --gpu-memory-utilization 0.85 --trust-remote-code \
        --mamba_ssm_cache_dtype float32 --enable-lora --max-lora-rank 16 --lora-modules sft=$SFT \
        --reasoning-parser nemotron_v3 >/dev/null
    wait_vllm
    echo "== $(date) sampling"
    (cd $SK && PYTHONPATH=$B .venv/bin/python $B/sample_policy.py --model sft --split train --n $N --out $SAMPLES) || exit 1
fi

# 2. simulate and build groups
echo "== $(date) simulating samples on Modal"
(cd $H && ~/.local/bin/modal run buildops/modal_search.py::score_jobs --jobs-file runs/samples_$NAME.jsonl \
    --out samples_${NAME}_scored.jsonl 2>&1 | grep -E "simulations|done|results|Error|Traceback") || exit 1
(cd $SK && PYTHONPATH=$B .venv/bin/python $B/build_grpo.py --samples $B/runs/samples_${NAME}_scored.jsonl \
    --out $DATA/grpo/train_$NAME.jsonl) || exit 1

# 3. merge the SFT adapter
MERGED=$S/checkpoints/buildops-merged-$NAME
docker rm -f buildops-vllm >/dev/null 2>&1 || true
if [ ! -f $MERGED/config.json ]; then
    echo "== $(date) merging $SFT -> $MERGED"
    (cd $H/halo-repo && ~/.local/bin/whitehalo run merge-peft-adapters --scratch $S -- --adapter_dir $SFT --output_dir $MERGED --base_revision $REV) \
        > $S/logs/merge_$NAME.log 2>&1
    [ -f $MERGED/config.json ] || { echo "merge failed"; tail -30 $S/logs/merge_$NAME.log; exit 1; }
fi

# 4. offline GRPO
sed -e "s#^model_name_or_path: MODEL#model_name_or_path: $MERGED#" -e "s#^- DATASET#- $DATA/grpo/train_$NAME.jsonl#" \
    -e "s#^output_dir: OUTPUT#output_dir: $S/checkpoints/buildops-grpo-$NAME#" \
    $S/configs/buildops-grpo-template.yaml > $S/configs/buildops-grpo-$NAME.yaml
echo "== $(date) offline GRPO"
(cd $H/halo-repo && ~/.local/bin/whitehalo launch grpo/offline $S/configs/buildops-grpo-$NAME.yaml --scratch $S \
    --name buildops-$NAME) > $S/logs/train_$NAME.log 2>&1
grep -q '"returncode": 0' $S/logs/train_$NAME.log || { echo "GRPO failed:"; grep -v -i warn $S/logs/train_$NAME.log | grep -B2 -A10 Traceback | head -40; exit 1; }

# 5. serve and evaluate
CK=$S/checkpoints/buildops-grpo-$NAME
MODULES=""
for c in $(ls -d $CK/checkpoint-* | sort -t- -k2 -n); do MODULES="$MODULES $NAME-$(basename $c | sed 's/checkpoint-/s/')=$c"; done
echo "== $(date) serving merged model with adapters:$MODULES"
docker run -d --name buildops-vllm --gpus all --ipc=host --network host -v $S:$S -e HF_HOME=$S/hf -e HF_HUB_OFFLINE=1 \
    $VLLM_IMAGE $MERGED --served-model-name merged-$NAME --port 8011 --max-model-len 8192 --max-num-seqs 32 \
    --gpu-memory-utilization 0.85 --trust-remote-code --mamba_ssm_cache_dtype float32 --enable-lora --max-lora-rank 16 \
    --max-loras 4 --lora-modules $MODULES --reasoning-parser nemotron_v3 >/dev/null
wait_vllm
for model in merged-$NAME $(for m in $MODULES; do echo ${m%%=*}; done); do
    echo "== $(date) dev eval $model"
    (cd $SK && PYTHONPATH=$B .venv/bin/python $B/eval_plans.py --split dev --model $model --seed 0 \
        --out $B/runs/eval/${model}_dev_s0 --sim-workers 12 2>&1 | grep -v -i warn | tail -1)
done
echo "== $(date) GRPO round $NAME done"
