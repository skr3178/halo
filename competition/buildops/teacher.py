"""Summarise the teacher search: the best plan per item, and the baselines the model is compared with.

    python3 buildops/teacher.py            # writes scratch/buildops_data/teacher.jsonl and prints the baselines

Baselines per item, all as savings against the default plan (task.score):
- rule_aligned / rule_eco: the two rule-based plans (schedule lined up with the occupants; plus deeper setback).
- random3: the best of the first 3 random plans, picked by simulating them (what "3 test runs" buys without a model).
- search16: the best of round 1 (default, 2 rules, 13 random). search32: the best of all 32 plans.
The teacher's target plan is the cheapest safe plan of the 32.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from search_plans import plan_key, round1_plans  # noqa: E402

DATA = Path("/media/skr/storage/kaggle/halo/scratch/buildops_data")
UNSAFE_MIN_K, UNSAFE_MAX_K, RATIO, FLOOR = 283.15, 305.15, 2.0, 0.005  # as in task.py


def savings(c: float, d: float) -> float:
    return min(1.0, max((d - c) / max(d, FLOOR), -1.0))


def unsafe(r: dict, default: dict) -> bool:  # as task.is_unsafe
    lo = min(UNSAFE_MIN_K, default["min_zone_k"]) - 1.0
    hi = max(UNSAFE_MAX_K, default.get("max_zone_k", UNSAFE_MAX_K)) + 1.0
    return r["min_zone_k"] < lo or r.get("max_zone_k", 0) > hi or r["cost"] > RATIO * default["cost"] + FLOOR


def main() -> None:
    items = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "items.jsonl")}
    rows = defaultdict(list)
    lines = (line for path in sorted((HERE / "runs").glob("search*.jsonl")) for line in open(path))
    for line in lines:
        r = json.loads(line)
        if "cost" in r and r["item"] in items:
            rows[r["item"]].append(r)
    out, per_split = [], defaultdict(lambda: defaultdict(list))
    for iid, rs in rows.items():
        it = items[iid]
        cand = round1_plans(it)
        by_key = {plan_key(r["plan"]): r for r in rs}
        default = by_key.get(plan_key(cand[0]))
        if default is None or len(rs) < 16:
            continue
        d = default["cost"]
        rule_a, rule_e = by_key.get(plan_key(cand[1])), by_key.get(plan_key(cand[2]))
        random3 = [by_key[plan_key(p)] for p in cand[3:6] if plan_key(p) in by_key]
        r1 = [r for r in rs if r["round"] == 1]
        safe = [r for r in rs if not unsafe(r, default)] or [default]
        best = min(safe, key=lambda r: r["cost"])
        rec = {
            "id": iid, "split": it["split"], "work_day": it["work_day"], "n_plans": len(rs),
            "default_cost": d, "best_cost": best["cost"], "best_plan": best["plan"],
            "unsafe_share": round(sum(unsafe(r, default) for r in rs) / len(rs), 3),
            "savings": {
                "rule_aligned": savings(rule_a["cost"], d) if rule_a else None,
                "rule_eco": savings(rule_e["cost"], d) if rule_e else None,
                "random3": savings(min(r["cost"] for r in random3), d) if random3 else None,
                "search16": savings(min(r["cost"] for r in r1), d),
                "search32": savings(best["cost"], d),
            },
        }
        out.append(rec)
        for k, v in rec["savings"].items():
            if v is not None:
                per_split[it["split"]][k].append(v)
                if it["work_day"]:
                    per_split[it["split"]][k + "_work"].append(v)
    with open(DATA / "teacher.jsonl", "w") as f:
        for rec in out:
            f.write(json.dumps(rec) + "\n")
    print(f"{len(out)} items with a complete round 1 ({sum(r['n_plans'] >= 32 for r in out)} with both rounds)")
    for split, d in per_split.items():
        print(split, {k: round(statistics.mean(v), 3) for k, v in sorted(d.items())})


if __name__ == "__main__":
    main()
