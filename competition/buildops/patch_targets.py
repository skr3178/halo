"""Patch the smooth SFT targets where the simulator says they fail (v8 targets).

    python3 buildops/patch_targets.py --targets scratch/buildops_data/smooth_rf5_refine3.jsonl \
        --anchor-scored buildops/runs/refine4_scored.jsonl buildops/runs/refine4_anchor_scored.jsonl \
        --fallback scratch/buildops_data/teacher_refine3.jsonl --out scratch/buildops_data/smooth_rf5_refine3_patched.jsonl

The smoother's plans are what the student learns to write, but they are predictions, not simulated choices: about 6%
of them blow up when simulated (refine3: 182 of 2,893 train days; refine4 so far: 50 of 767). The student copies that
rate (dev greedy unsafe 7.8%). Here every target has been simulated (sample 0 of refine4 is the target itself). A target
is kept when it is safe and no costlier than the default plan. Otherwise it is replaced by the cheapest safe plan among
the refine4 samples of that day, the previous round's pick and the default plan. Kept targets stay smooth; only the
failures change. Train split only; other rows pass through unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from build_pairs import is_safe, load_defaults  # noqa: E402
from search_plans import plan_key, round1_plans  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--anchor-scored", nargs="+", required=True, help="scored files holding sample 0 = the target")
    ap.add_argument("--fallback", required=True, help="previous round's picks (teacher format, with best_cost)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(task.DATA / "items.jsonl")}
    defaults = load_defaults(items)
    sims = defaultdict(list)
    for path in args.anchor_scored:
        for line in open(path):
            r = json.loads(line)
            if "cost" in r:
                sims[r["item"]].append(r)
    fallback = {json.loads(l)["id"]: json.loads(l) for l in open(args.fallback)}
    stats, out = Counter(), []
    for line in open(args.targets):
        t = json.loads(line)
        iid = t["id"]
        if t["split"] != "train":
            out.append(t); continue
        d = defaults.get(iid)
        rs = sims.get(iid, [])
        anchor = next((r for r in rs if r.get("sample") == 0 and plan_key(r["plan"]) == plan_key(t["best_plan"])), None)
        if d is None or anchor is None:
            stats["not simulated, kept"] += 1
            out.append(t); continue
        stats["simulated"] += 1
        if is_safe(anchor, d) and anchor["cost"] <= d["cost"]:
            out.append({**t, "target_cost": anchor["cost"], "default_cost": d["cost"], "patched": False}); continue
        stats["unsafe" if not is_safe(anchor, d) else "costlier than default"] += 1
        cands = [(r["cost"], r["plan"], "refine4 sample") for r in rs if r.get("sample") != 0 and is_safe(r, d)]
        f = fallback.get(iid)
        if f is not None:
            cands.append((f["best_cost"], f["best_plan"], "round-3 pick"))
        cands.append((d["cost"], round1_plans(items[iid])[0], "default plan"))
        cost, plan, src = min(cands, key=lambda c: c[0])
        stats[f"replaced by {src}"] += 1
        out.append({**t, "best_plan": plan, "target_cost": cost, "default_cost": d["cost"], "patched": True,
                    "replaced_plan": t["best_plan"]})
    with open(args.out, "w") as fo:
        for t in out:
            fo.write(json.dumps(t) + "\n")
    for k in sorted(stats):
        print(f"{k:28s} {stats[k]}")
    print(f"{len(out)} targets -> {args.out}")


if __name__ == "__main__":
    main()
