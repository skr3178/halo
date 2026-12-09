#!/bin/bash
# The final model's recipe, end to end, from the published training data. Runs inside Halo's image (1.3.0) with this
# checkout at /workspace, on one GPU (we trained on one B200: SFT ~26 min, SMPO ~12 min; merges ~5 min on CPU).
#
#   whitehalo shell -- bash competition/buildops/final_recipe.sh
#
# 1. SFT        configs/final/buildops-final-sft.yaml   (LoRA r16, 2 epochs, seed 0)
# 2. merge      Halo's merge-peft-adapters (base model + SFT adapter -> full weights)
# 3. SMPO       configs/final/buildops-final-smpo.yaml  (LoRA r16 on the merged SFT model, 2 epochs, seed 0)
# 4. merge      lora_merge.py merge (Halo's tool cannot load a merged Nemotron-H checkpoint: its modeling file needs
#               mamba-ssm, which the image lacks), W' = W + (alpha / r) * B @ A
# 5. blend      lora_merge.py blend: 0.9 * step 4 + 0.1 * base model (wins back general skills, keeps the task score)
#
# Output: /workspace/buildops_out/final (the model we published). Evaluate it with eval_command.py.
set -euo pipefail
cd /workspace
B=competition/buildops
DATA=/workspace/buildops_data
OUT=/workspace/buildops_out
BASE=nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
REV=dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f
DATA_REPO=${BUILDOPS_DATA_REPO:-sangramrout/buildops-nemotron-train}
mkdir -p "$DATA" "$OUT"

last_ckpt() { ls -d "$1"/checkpoint-* | sort -t- -k2 -n | tail -n 1; }

echo "== data: $DATA_REPO -> $DATA"
python3 - "$DATA_REPO" "$DATA" <<'EOF'
import sys
from huggingface_hub import hf_hub_download
for f in ("train_v7.jsonl", "pairs_v1.jsonl"):
    print(hf_hub_download(sys.argv[1], f, repo_type="dataset", local_dir=sys.argv[2]))
EOF

echo "== 1/5 SFT"
halo launch sft $B/configs/final/buildops-final-sft.yaml
SFT=$(last_ckpt $OUT/sft)

echo "== 2/5 merge SFT adapter ($SFT)"
halo run merge-peft-adapters --adapter_dir "$SFT" --output_dir $OUT/sft-merged --streaming --base_revision $REV

echo "== 3/5 SMPO"
halo launch smpo $B/configs/final/buildops-final-smpo.yaml
SMPO=$(last_ckpt $OUT/smpo)

echo "== 4/5 merge SMPO adapter ($SMPO)"
python3 $B/lora_merge.py merge --base $OUT/sft-merged --adapter "$SMPO" --out $OUT/smpo-merged

echo "== 5/5 blend 0.9 with the base model"
BASE_DIR=$(python3 -c "from huggingface_hub import snapshot_download as s; print(s('$BASE', revision='$REV'))")
python3 $B/lora_merge.py blend --a $OUT/smpo-merged --b "$BASE_DIR" --w 0.9 --out $OUT/final

echo "== done: $OUT/final"
echo "evaluate: python3 $B/eval_command.py --model $OUT/final --seed 0   (in Halo's vLLM image)"
