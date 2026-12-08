"""v9 training targets: the v8 patch rule plus "take a clearly better simulated plan" (8 Dec).

    cd <starter kit> && .venv/bin/python /media/skr/storage/kaggle/halo/buildops/build_v9_targets.py \
        --thresholds 1 3 5 10 inf --out-dir /media/skr/storage/kaggle/halo/scratch/buildops_data/v9

refine4 simulated, per train day, the v7 target (sample 0) and 12 perturbations of it. v8 only replaced targets that
were unsafe or costlier than the default plan. Here a safe target is also replaced when the cheapest safe candidate
(refine4 samples, the round-3 pick, the default plan) saves at least THRESHOLD points more (savings = cost cut /
max(default, floor)). threshold inf = the v8 rule.

Earlier rounds found that raw search winners are hard to learn (noisy targets), so each variant also gets a
smoothness check: out-of-fold R^2 (random forest, 5 folds grouped by building, the smoother's features) of predicting
the target knobs from what the model sees. The v8 targets are the reference.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from build_pairs import is_safe, load_defaults  # noqa: E402
from plan_space import KNOBS  # noqa: E402
from search_plans import plan_key, round1_plans  # noqa: E402
from smooth_teacher import features  # noqa: E402

DATA = Path("/media/skr/storage/kaggle/halo/scratch/buildops_data")


def sv(cost: float, d: dict) -> float:
    return (d["cost"] - cost) / max(d["cost"], task.COST_FLOOR)


def smoothness(rows: list[dict], items: dict) -> tuple[float, dict]:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold
    knobs = list(KNOBS)
    X = np.array([features(items[r["id"]]) for r in rows])
    Y = np.array([[r["best_plan"][k] for k in knobs] for r in rows])
    g = np.array([items[r["id"]]["building"] for r in rows])
    oof = np.zeros_like(Y)
    for tr, te in GroupKFold(n_splits=5).split(X, Y, g):
        m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5, n_jobs=12, random_state=0)
        oof[te] = m.fit(X[tr], Y[tr]).predict(X[te])
    r2 = 1 - ((oof - Y) ** 2).sum(0) / np.maximum(((Y - Y.mean(0)) ** 2).sum(0), 1e-12)
    return float(r2.mean()), {k: round(float(v), 2) for k, v in zip(knobs, r2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default=str(DATA / "smooth_rf5_refine3.jsonl"))
    ap.add_argument("--v8", default=str(DATA / "smooth_rf5_refine3_patched.jsonl"))
    ap.add_argument("--scored", nargs="+", default=[str(HERE / "runs/refine4_scored.jsonl")])
    ap.add_argument("--fallback", default=str(DATA / "teacher_refine3.jsonl"))
    ap.add_argument("--thresholds", nargs="+", default=["1", "3", "5", "10", "inf"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--better-from", choices=["all", "refine4"], default="all",
                    help="refine4: a safe target is only replaced by a nearby refine4 perturbation, not a far search pick")
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    items = {json.loads(l)["id"]: json.loads(l) for l in open(task.DATA / "items.jsonl")}
    defaults = load_defaults(items)
    sims = defaultdict(list)
    for path in args.scored:
        for line in open(path):
            r = json.loads(line)
            if "cost" in r:
                sims[r["item"]].append(r)
    fallback = {json.loads(l)["id"]: json.loads(l) for l in open(args.fallback)}
    base = [json.loads(l) for l in open(args.targets)]
    v8 = [json.loads(l) for l in open(args.v8) if json.loads(l)["split"] == "train"]

    summary = []
    r2_v8, per_v8 = smoothness(v8, items)
    print(f"v8 targets: smoothness R^2 {r2_v8:.3f} {per_v8}")
    for thr_s in args.thresholds:
        thr = math.inf if thr_s == "inf" else float(thr_s) / 100
        stats, out, gains = Counter(), [], []
        for t in base:
            iid = t["id"]
            if t["split"] != "train":
                out.append(t); continue
            d, rs = defaults.get(iid), sims.get(iid, [])
            anchor = next((r for r in rs if r.get("sample") == 0 and plan_key(r["plan"]) == plan_key(t["best_plan"])), None)
            if d is None or anchor is None:
                stats["not simulated, kept"] += 1; out.append(t); continue
            cands = [(r["cost"], r["plan"], "refine4 sample") for r in rs if r.get("sample") != 0 and is_safe(r, d)]
            f = fallback.get(iid)
            if f is not None:
                cands.append((f["best_cost"], f["best_plan"], "round-3 pick"))
            cands.append((d["cost"], round1_plans(items[iid])[0], "default plan"))
            bc, bp, src = min(cands, key=lambda c: c[0])
            ok0 = is_safe(anchor, d) and anchor["cost"] <= d["cost"]
            if ok0 and args.better_from == "refine4":
                near = [c for c in cands if c[2] == "refine4 sample"] or [(anchor["cost"], t["best_plan"], "kept")]
                bc, bp, src = min(near, key=lambda c: c[0])
            ok = is_safe(anchor, d) and anchor["cost"] <= d["cost"]
            if ok and not (sv(bc, d) - sv(anchor["cost"], d) >= thr):
                stats["kept"] += 1
                out.append({**t, "target_cost": anchor["cost"], "default_cost": d["cost"], "patched": False})
                gains.append(sv(anchor["cost"], d)); continue
            if ok and sv(bc, d) <= sv(anchor["cost"], d):   # nothing better after all
                stats["kept"] += 1
                out.append({**t, "target_cost": anchor["cost"], "default_cost": d["cost"], "patched": False})
                gains.append(sv(anchor["cost"], d)); continue
            stats[("better: " if ok else "unsafe/costlier: ") + src] += 1
            out.append({**t, "best_plan": bp, "target_cost": bc, "default_cost": d["cost"], "patched": True,
                        "replaced_plan": t["best_plan"]})
            gains.append(sv(bc, d))
        path = out_dir / f"targets_v9_{args.better_from}_thr{thr_s}.jsonl"
        with open(path, "w") as fo:
            for t in out:
                fo.write(json.dumps(t) + "\n")
        r2, per = smoothness([t for t in out if t["split"] == "train"], items)
        n_rep = sum(v for k, v in stats.items() if k.startswith(("better", "unsafe")))
        row = {"threshold_pts": thr_s, "mean_target_savings": round(100 * float(np.mean(gains)), 1),
               "replaced": n_rep, "smoothness_r2": round(r2, 3), "per_knob_r2": per, "counts": dict(stats),
               "file": str(path)}
        summary.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "per_knob_r2"}))
    summary.append({"threshold_pts": "v8 reference", "smoothness_r2": round(r2_v8, 3), "per_knob_r2": per_v8})
    (out_dir / f"summary_{args.better_from}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
