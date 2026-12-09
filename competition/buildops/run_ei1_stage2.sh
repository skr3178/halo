#!/bin/bash
# Expert iteration round 1, stage 2 (after modal_sample.py): simulate, build targets, SFT (v8 recipe), merge, dev eval.
set -uo pipefail
H=/media/skr/storage/kaggle/halo; cd $H
set -a; . ./.env >/dev/null 2>&1; set +a
export MODAL_IMAGE_BUILDER_VERSION=2025.06
MODAL=$HOME/.local/bin/modal
SK=/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit
B=$H/buildops; D=$H/scratch/buildops_data; R=$B/runs/ei1
PY="env PYTHONPATH=$B $SK/.venv/bin/python"
echo "== $(date) jobs"
(cd $SK && $PY $B/ei_targets.py jobs --replies $R/replies.jsonl --out $R/jobs.jsonl) || exit 1
echo "== $(date) simulate on Modal"
$MODAL run buildops/modal_search.py::score_jobs --jobs-file $R/jobs.jsonl --out ei1/scored.jsonl 2>&1 | grep -E "simulations|results|Error|Traceback|done,"
echo "== $(date) targets"
(cd $SK && $PY $B/ei_targets.py targets --replies $R/replies.jsonl --scored $R/scored.jsonl --margin ${MARGIN:-2} --out $D/ei1/targets_ei1.jsonl) || exit 1
python3 - $D/ei1/targets_ei1.jsonl.summary.json <<'PY' || { echo "== $(date) GATE: targets too weak, stopping before SFT"; exit 2; }
import json, sys
s = json.load(open(sys.argv[1]))
gain = s["target_sv"] - s["greedy_sv"]
print(f"GATE: target {s['target_sv']}% vs greedy {s['greedy_sv']}% (+{gain:.1f} pts), best-of-9 {s['best_sv']}%, R2 {s.get('smoothness_r2')}")
sys.exit(0 if gain >= 2 and s.get("smoothness_r2", 1) >= 0.5 else 1)
PY
(cd $SK && $PY $B/build_sft.py --out $D/sft/train_ei1.jsonl --teacher $D/ei1/targets_ei1.jsonl --paraphrases $D/note_paraphrases.json --extra $D/sft/replay_v1.jsonl $D/sft/replay_v2.jsonl $D/sft/replay_v3.jsonl) || exit 1
echo "== $(date) SFT on Modal B200"
$MODAL run buildops/modal_train.py --method sft --config scratch/configs/buildops-sft-ei1-modal.yaml --name sft-ei1 --upload $D/sft/train_ei1.jsonl > $R/train.log 2>&1
grep -q "^exit 0 after" $R/train.log || { echo "training failed"; grep -v -i warn $R/train.log | tail -20; exit 1; }
CK=$($MODAL volume ls buildops-halo /checkpoints/buildops-sft-ei1 | grep -o "checkpoint-[0-9]*" | sort -t- -k2 -n | tail -1)
echo "== $(date) merge $CK"
$MODAL run buildops/modal_train.py --method run --name merge-ei1 --config "merge-peft-adapters -- --adapter_dir /mnt/halo/checkpoints/buildops-sft-ei1/$CK --output_dir /mnt/halo/checkpoints/buildops-ei1-merged --streaming --base_revision dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f" 2>&1 | grep -v -i warn | tail -n 3
echo "== $(date) dev eval"
$MODAL run buildops/modal_eval4b.py --spec buildops/runs/eval4b_ei1.json > $R/eval_ei1.log 2>&1
tail -n 12 $R/eval_ei1.log
echo "== $(date) stage 2 done"
