#!/bin/bash
# SMPO v2 follow-up (7 Dec): its greedy dev was 1.7% unsafe at +29.4%. Best of 4, general check, tool check.
# Uses the server after_v8b.sh left up (v7mmerged + LoRA smpo1/smpo2 on port 8011).
H=/media/skr/storage/kaggle/halo; S=$H/scratch; B=$H/buildops; SK=/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit
dev() {  # dev <model> <tag> [eval_plans args]
  local m=$1 tag=$2; shift 2
  (cd $SK && PYTHONPATH=$B .venv/bin/python $B/eval_plans.py --split dev --model $m --seed 0 --sim-workers 12 "$@" \
     --out $B/runs/eval/${m}_${tag}_dev 2>&1 | grep -v -i warn | tail -n 1 | cut -c1-260 | sed "s/^/$m $tag: /")
}
echo "== $(date) start; serving: $(curl -s localhost:8011/v1/models | python3 -c 'import sys,json; print([m["id"] for m in json.load(sys.stdin)["data"]])')"
dev smpo2 k4 --candidates 4
echo "== $(date) k4 done"
cd $H && python3 -I buildops/general_check.py --models smpo2 --out buildops/runs/general/smpo2 2>&1 | tail -n 2
cd $H && python3 -I buildops/tool_check.py --models smpo2 2>&1 | tail -n 3
echo "== $(date) all done"
