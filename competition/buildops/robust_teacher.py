"""Alternative teacher targets that stay away from cliffs, written as teacher-format files for build_sft/baseline_plans.

    python3 buildops/robust_teacher.py --rule closest --keep 0.85 --out scratch/buildops_data/teacher_closest85.jsonl

The argmin plan of a 32-plan search often sits next to a cliff (e.g. the lowest fan cap that still holds comfort
in that building); a student that imitates it with a little noise falls off. Rules, among the safe plans that keep
at least `keep` of the best savings:
- closest: the plan nearest the default plan (knobs scaled by their ranges): the least aggressive near-best plan
- medoid:  the plan with the smallest mean distance to the other near-best plans: the centre of the good region
- argmin:  the cheapest safe plan (what teacher.py writes)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from plan_space import DEFAULT_PLAN, KNOBS, clip_plan  # noqa: E402
from search_plans import plan_key, round1_plans  # noqa: E402

DATA = Path("/media/skr/storage/kaggle/halo/scratch/buildops_data")
LO_K, HI_K, RATIO, FLOOR = 283.15, 305.15, 2.0, 0.005


def dist(a: dict, b: dict) -> float:
    return sum(((a[k] - b[k]) / (hi - lo)) ** 2 for k, (lo, hi, _) in KNOBS.items()) ** 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["closest", "medoid", "argmin"], default="closest")
    ap.add_argument("--keep", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "items.jsonl")}
    runs = defaultdict(list)
    for path in sorted((HERE / "runs").glob("search*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if "cost" in r and r["item"] in items:
                runs[r["item"]].append(r)
    default = clip_plan(DEFAULT_PLAN)
    n, out = 0, open(args.out, "w")
    for iid, rs in runs.items():
        it = items[iid]
        dkey = plan_key(round1_plans(it)[0])
        d = next((r for r in rs if plan_key(r["plan"]) == dkey), None)
        if d is None or len(rs) < 16:
            continue
        lo = min(LO_K, d["min_zone_k"]) - 1
        hi = max(HI_K, d["max_zone_k"]) + 1
        safe = [r for r in rs if lo <= r["min_zone_k"] and r["max_zone_k"] <= hi and r["cost"] <= RATIO * d["cost"] + FLOOR]
        best = min(safe, key=lambda r: r["cost"])
        gain = d["cost"] - best["cost"]
        near = [r for r in safe if d["cost"] - r["cost"] >= args.keep * gain] if gain > 0 else [d]
        if args.rule == "argmin":
            pick = best
        elif args.rule == "closest":
            pick = min(near, key=lambda r: dist(r["plan"], default))
        else:
            pick = min(near, key=lambda r: sum(dist(r["plan"], o["plan"]) for o in near))
        sav = (d["cost"] - pick["cost"]) / max(d["cost"], FLOOR)
        out.write(json.dumps({"id": iid, "split": it["split"], "work_day": it["work_day"], "n_plans": len(rs),
                              "n_near": len(near), "default_cost": d["cost"], "best_cost": pick["cost"],
                              "best_plan": pick["plan"], "savings": {"target": round(max(-1, min(1, sav)), 4)}}) + "\n")
        n += 1
    out.close()
    print(f"{n} items -> {args.out}")


if __name__ == "__main__":
    main()
