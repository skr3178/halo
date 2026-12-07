"""Build offline GRPO groups: one row per train item, its plans as completions, their savings as rewards.

    cd <starter kit> && .venv/bin/python /media/skr/storage/kaggle/halo/buildops/build_grpo.py \
        --samples buildops/runs/samples_v2_scored.jsonl --out scratch/buildops_data/grpo/train_v3.jsonl

A group holds the model's own sampled plans (on-policy) plus the teacher's best and a few teacher plans spread
over the reward range, so each group has clear winners and losers. Reward = task.score savings (in [-1, 1]),
minus 0.5 for an unsafe plan. Groups whose rewards are all equal train nothing and are dropped.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from build_sft import plan_text  # noqa: E402
from search_plans import plan_key, round1_plans  # noqa: E402

UNSAFE_PENALTY = 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-per-group", type=int, default=4)
    args = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(task.DATA / "items.jsonl")}
    search = defaultdict(list)
    for path in sorted((HERE / "runs").glob("search*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if "cost" in r:
                search[r["item"]].append(r)
    samples = defaultdict(list)
    for line in open(args.samples):
        r = json.loads(line)
        if "cost" in r:
            samples[r["item"]].append(r)

    rows, skipped = [], 0
    for iid, own in samples.items():
        it = items[iid]
        if it["split"] != "train":
            continue
        rs = search.get(iid, [])
        dkey = plan_key(round1_plans(it)[0])
        default = next((r for r in rs if plan_key(r["plan"]) == dkey), None)
        if default is None:
            skipped += 1
            continue

        def reward(r):
            sc = task.score(r, default)
            return round(sc["savings"] - (UNSAFE_PENALTY if sc["unsafe"] else 0.0), 4)

        chosen = {}
        for r in own:
            chosen.setdefault(plan_key(r["plan"]), r)
        ranked = sorted(rs, key=lambda r: r["cost"])
        if ranked:
            picks = [ranked[0]] + [ranked[int(i * (len(ranked) - 1) / max(1, args.teacher_per_group - 1))]
                                   for i in range(1, args.teacher_per_group)]
            for r in picks:
                chosen.setdefault(plan_key(r["plan"]), r)
        group = list(chosen.values())
        rewards = [reward(r) for r in group]
        if len(set(rewards)) < 2:
            skipped += 1
            continue
        rows.append({"prompt": task.messages(it),
                     "completions": [[{"role": "assistant", "content": plan_text(r["plan"])}] for r in group],
                     "rewards": rewards})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sizes = [len(r["rewards"]) for r in rows]
    print(f"{len(rows)} groups (mean size {sum(sizes) / max(1, len(sizes)):.1f}), {skipped} skipped -> {args.out}")


if __name__ == "__main__":
    main()
