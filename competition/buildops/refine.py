"""Anchored refinement (one policy-iteration step around a smooth teacher).

    python3 buildops/refine.py jobs --anchors scratch/buildops_data/smooth_rf_argmin1.jsonl --k 12 --sigma 0.12 --out runs/refine1_jobs.jsonl
    modal run buildops/modal_search.py::score_jobs --jobs-file runs/refine1_jobs.jsonl --out refine1_scored.jsonl
    python3 buildops/refine.py pick --anchors ... --scored buildops/runs/refine1_scored.jsonl --out scratch/buildops_data/teacher_refine1.jsonl

jobs: for every train item, the anchor plan (the smooth teacher's prediction) plus k Gaussian perturbations of it
(sigma = fraction of each knob's range). pick: the cheapest safe plan among them (the anchor wins ties), in the
teacher format, so the next smoother or SFT round can use it. Targets stay close to a smooth function of the inputs,
but every one is checked in the simulator.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from plan_space import KNOBS, clip_plan  # noqa: E402
from search_plans import plan_key, round1_plans  # noqa: E402

DATA = Path("/media/skr/storage/kaggle/halo/scratch/buildops_data")
LO_K, HI_K, RATIO, FLOOR = 283.15, 305.15, 2.0, 0.005


def perturb(plan: dict, sigma: float, rng: random.Random) -> dict:
    out = {}
    for k, (lo, hi, kind) in KNOBS.items():
        out[k] = plan[k] + rng.gauss(0, sigma * (hi - lo))
    return clip_plan(out)


def cmd_jobs(args) -> None:
    items = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "items.jsonl")}
    anchors = {json.loads(l)["id"]: json.loads(l)["best_plan"] for l in open(args.anchors)}
    n = 0
    with open(args.out, "w") as f:
        for iid, a in anchors.items():
            if items[iid]["split"] != "train":
                continue
            rng = random.Random(f"{args.tag}:{iid}")
            plans, seen = [clip_plan(a)], {plan_key(clip_plan(a))}
            while len(plans) < args.k + 1:
                p = perturb(plans[0], args.sigma, rng)
                if plan_key(p) not in seen:
                    seen.add(plan_key(p)); plans.append(p)
            for s, p in enumerate(plans):
                f.write(json.dumps({"item": iid, "sample": s, "plan": p}) + "\n")
                n += 1
    print(f"{n} jobs -> {args.out}")


def cmd_pick(args) -> None:
    items = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "items.jsonl")}
    defaults = {}
    for path in sorted((HERE / "runs").glob("search*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if "cost" in r and r["item"] in items and plan_key(r["plan"]) == plan_key(round1_plans(items[r["item"]])[0]):
                defaults[r["item"]] = r
    scored = defaultdict(list)
    for path in args.scored:
        for line in open(path):
            r = json.loads(line)
            if "cost" in r:
                scored[r["item"]].append(r)
    n, gains = 0, []
    with open(args.out, "w") as f:
        for iid, rs in scored.items():
            d = defaults.get(iid)
            if d is None:
                continue
            lo = min(LO_K, d["min_zone_k"]) - 1
            hi = max(HI_K, d["max_zone_k"]) + 1
            safe = [r for r in rs if lo <= r["min_zone_k"] and r["max_zone_k"] <= hi and r["cost"] <= RATIO * d["cost"] + FLOOR]
            anchor = next((r for r in rs if r.get("sample") == 0), None)
            if not safe:
                pick = d  # nothing near the anchor is safe: fall back to the default plan
            else:
                pick = min(safe, key=lambda r: (r["cost"], r.get("sample", 0)))
            sav = (d["cost"] - pick["cost"]) / max(d["cost"], FLOOR)
            if anchor is not None:
                gains.append(sav - (d["cost"] - anchor["cost"]) / max(d["cost"], FLOOR))
            it = items[iid]
            f.write(json.dumps({"id": iid, "split": it["split"], "work_day": it["work_day"], "default_cost": d["cost"],
                                "best_cost": pick["cost"], "best_plan": pick["plan"],
                                "savings": {"target": round(max(-1, min(1, sav)), 4)}}) + "\n")
            n += 1
    print(f"{n} items -> {args.out}; mean savings gain of the pick over the anchor {sum(gains) / max(1, len(gains)):+.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs")
    j.add_argument("--anchors", required=True)
    j.add_argument("--k", type=int, default=12)
    j.add_argument("--sigma", type=float, default=0.12)
    j.add_argument("--tag", default="refine1")
    j.add_argument("--out", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--anchors", required=True)
    p.add_argument("--scored", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    cmd_jobs(args) if args.cmd == "jobs" else cmd_pick(args)


if __name__ == "__main__":
    main()
