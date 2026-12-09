"""Offline GRPO pilot data (9 Dec 2026): groups from the expert-iteration samples, no new simulations.

    cd <starter kit> && PYTHONPATH=<halo>/buildops .venv/bin/python <halo>/buildops/build_grpo_pilot.py \
        --days 400 --out <halo>/scratch/buildops_data/grpo/pilot_ei1_400.jsonl

One row per train day: prompt = the day's chat (task.messages, as sampled), completions = merged SMPO v2's own 9
replies (greedy + 8 at T 0.8, verbatim, so the data is on-policy), reward = savings vs the default plan, or -1 for an
unsafe or invalid plan (the "unsafe = -100%" rule the dev comparison uses). Groups whose rewards are all equal train
nothing and are skipped.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from build_pairs import is_safe, load_defaults  # noqa: E402
from build_v9_targets import sv  # noqa: E402
from search_plans import plan_key  # noqa: E402

R = HERE / "runs" / "ei1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(task.DATA / "items.jsonl")}
    defaults = load_defaults(items)
    prompts = {json.loads(l)["item"]: json.loads(l)["messages"] for l in open(R / "prompts.jsonl")}
    sim = {}
    for line in open(R / "scored.jsonl"):
        s = json.loads(line)
        if "cost" in s:
            sim[(s["item"], plan_key(s["plan"]))] = s
    groups = defaultdict(list)
    for line in open(R / "replies.jsonl"):
        r = json.loads(line)
        plan, info = task.parse_plan(r["reply"])
        d = defaults.get(r["item"])
        s = sim.get((r["item"], plan_key(plan))) if plan and info["valid"] else None
        reward = sv(s["cost"], d) if (s and d and is_safe(s, d)) else -1.0
        groups[r["item"]].append((r["reply"] or "", round(max(-1.0, min(1.0, reward)), 4)))
    ids = sorted(i for i, g in groups.items() if i in defaults and len({x[1] for x in g}) > 1)
    random.Random(args.seed).shuffle(ids)
    ids = ids[:args.days]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for i in ids:
            g = groups[i]
            f.write(json.dumps({"prompt": prompts[i],
                                "completions": [[{"role": "assistant", "content": c}] for c, _ in g],
                                "rewards": [w for _, w in g]}) + "\n")
    rw = [w for i in ids for _, w in groups[i]]
    print(json.dumps({"rows": len(ids), "eligible_days": len(set(groups) & set(defaults)),
                      "mean_reward": round(statistics.mean(rw), 4), "unsafe_or_invalid": round(sum(w == -1.0 for w in rw) / len(rw), 4),
                      "mean_best_in_group": round(statistics.mean(max(w for _, w in groups[i]) for i in ids), 4)}))


if __name__ == "__main__":
    main()
