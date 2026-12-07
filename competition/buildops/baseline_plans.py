"""Non-language-model baselines, scored exactly like a model (eval_plans' rows and summary):

- centroid: one fixed plan for every day, the average of the teacher's best plans on train items.
- knn: the average best plan of the 5 most similar train items (station, construction, day type, note type,
  schedule, occupants, size, the day's temperatures). It reads the note's type from the item's metadata, which a
  real system would not have: an upper bound for a rule system with perfect note parsing.

    cd <starter kit> && .venv/bin/python /media/skr/storage/kaggle/halo/buildops/baseline_plans.py --split dev --policy centroid --out ...
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from eval_plans import DEFAULT_KEY, _init_worker, _simulate, known_defaults, plan_key, summarize  # noqa: E402
from plan_space import DEFAULT_PLAN, KNOBS, clip_plan  # noqa: E402


def average_plan(plans: list[dict]) -> dict:
    return clip_plan({k: statistics.mean(p[k] for p in plans) for k in KNOBS})


def features(it: dict) -> tuple[tuple, list[float]]:
    f, w = it["facts"], it["weather"]
    cat = (it["station"], f["construction"], it["work_day"], it["holiday"], (it.get("note") or {}).get("type"))
    num = [f["occupied_from_h"] / 3, f["occupied_to_h"] / 3, f["occupants_per_room"], f["floors"],
           f["floor_area_m2"] / 2000, statistics.mean(w["hourly_c"]) / 5, w["low_c"] / 5, w["high_c"] / 5]
    return cat, num


def knn_plan(it: dict, train: list[tuple[dict, dict]], k: int = 5) -> dict:
    cat, num = features(it)
    scored = []
    for t_item, t_rec in train:
        c2, n2 = features(t_item)
        d = sum(3.0 for a, b in zip(cat, c2) if a != b) + sum((a - b) ** 2 for a, b in zip(num, n2)) ** 0.5
        scored.append((d, t_rec["best_plan"]))
    scored.sort(key=lambda x: x[0])
    return average_plan([p for _, p in scored[:k]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--policy", choices=["centroid", "knn", "file"], required=True)
    ap.add_argument("--sim-workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default=str(task.DATA / "teacher.jsonl"))
    ap.add_argument("--plans", help="teacher-format file whose best_plan is used as is (--policy file)")
    args = ap.parse_args()
    items = [json.loads(l) for l in open(task.DATA / "items.jsonl")]
    by_id = {it["id"]: it for it in items}
    teacher = [json.loads(l) for l in open(args.teacher)]
    train = [(by_id[t["id"]], t) for t in teacher if t["split"] == "train"]
    evals = [it for it in items if it["split"] == args.split]
    centroid = average_plan([t["best_plan"] for _, t in train])
    if args.policy == "file":
        given = {json.loads(l)["id"]: json.loads(l)["best_plan"] for l in open(args.plans)}
        plans = [clip_plan(given[it["id"]]) for it in evals]
    else:
        plans = [centroid if args.policy == "centroid" else knn_plan(it, train) for it in evals]

    defaults = known_defaults(HERE / "runs" / "search.jsonl")
    jobs, owners = [], []
    for i, (it, plan) in enumerate(zip(evals, plans)):
        if plan_key(plan) != DEFAULT_KEY:
            jobs.append((it["config"], it["date"], plan, it.get("overrides"))); owners.append(("plan", i))
        if it["id"] not in defaults:
            jobs.append((it["config"], it["date"], clip_plan(DEFAULT_PLAN), it.get("overrides"))); owners.append(("default", i))
    t0 = time.time()
    with ProcessPoolExecutor(args.sim_workers, initializer=_init_worker, initargs=(str(task.KIT),)) as ex:
        sims = list(ex.map(_simulate, jobs))
    plan_res, def_res = {}, {it["id"]: defaults[it["id"]] for it in evals if it["id"] in defaults}
    for (kind, i), r in zip(owners, sims):
        if kind == "plan":
            plan_res[i] = r
        else:
            def_res[evals[i]["id"]] = r
    rows = []
    for i, (it, plan) in enumerate(zip(evals, plans)):
        d = def_res[it["id"]]
        r = plan_res.get(i, d)
        if "error" in r:
            r = d
        rows.append({"id": it["id"], "work_day": it["work_day"], "note": (it.get("note") or {}).get("type"),
                     "valid": True, "complete": True, "plan": plan, "cost": r["cost"], "default_cost": d["cost"],
                     "min_zone_k": r["min_zone_k"], **task.score(r, d)})
    summary = summarize(rows)
    summary["plain"] = summarize([r for r in rows if not r["note"]])
    summary["notes"] = summarize([r for r in rows if r["note"]]) if any(r["note"] for r in rows) else None
    summary.update({"split": args.split, "model": args.policy, "simulation_s": round(time.time() - t0),
                    "centroid": centroid if args.policy == "centroid" else None})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("model", "n", "mean_savings", "unsafe_rate")}),
          "plain", summary["plain"]["mean_savings"], "notes", (summary["notes"] or {}).get("mean_savings"))


if __name__ == "__main__":
    main()
