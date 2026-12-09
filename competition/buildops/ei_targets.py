"""Expert iteration round 1 (8 Dec 2026): from sampled replies to SFT targets.

    cd <starter kit>
    .venv/bin/python <halo>/buildops/ei_targets.py jobs  --replies runs/ei1/replies.jsonl --out runs/ei1/jobs.jsonl
    (modal run buildops/modal_search.py::score_jobs --jobs-file runs/ei1/jobs.jsonl --out ei1/scored.jsonl)
    .venv/bin/python <halo>/buildops/ei_targets.py targets --replies ... --scored runs/ei1/scored.jsonl \
        --fallback <v8 targets> --margin 2 --out <targets.jsonl>

jobs: parse every reply (task.parse_plan, as the judge does), one simulation per distinct plan per day.
targets: per train day, candidates = the greedy reply (sample -1) and the N sampled replies. Target = the cheapest
safe candidate when it saves at least MARGIN points more than the greedy reply (or the greedy reply is invalid or
unsafe); otherwise the greedy reply itself (the model keeps what already works). A day with no safe candidate keeps
its v8 target (the fallback file). The targets are the model's own plans, so unlike v9's search winners they are
reachable by construction; the smoothness check (same as v9) says how learnable they look.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from build_pairs import is_safe, load_defaults  # noqa: E402
from build_v9_targets import smoothness, sv  # noqa: E402
from search_plans import plan_key  # noqa: E402


def parsed(replies: str) -> list[dict]:
    rows = []
    for line in open(replies):
        r = json.loads(line)
        plan, info = task.parse_plan(r["reply"])
        rows.append({"item": r["item"], "sample": r["sample"], "plan": plan if info["valid"] else None})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["jobs", "targets"])
    ap.add_argument("--replies", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scored", default="")
    ap.add_argument("--fallback", default=str(task.DATA / "smooth_rf5_refine3_patched.jsonl"))
    ap.add_argument("--margin", type=float, default=2.0, help="points of savings over the greedy reply")
    ap.add_argument("--no-smoothness", action="store_true")
    args = ap.parse_args()
    rows = parsed(args.replies)
    print(f"{len(rows)} replies, {sum(r['plan'] is not None for r in rows)} valid")

    if args.mode == "jobs":
        seen, n = set(), 0
        with open(args.out, "w") as f:
            for r in rows:
                if r["plan"] is None or (r["item"], plan_key(r["plan"])) in seen:
                    continue
                seen.add((r["item"], plan_key(r["plan"])))
                f.write(json.dumps({"item": r["item"], "sample": r["sample"], "plan": r["plan"]}) + "\n")
                n += 1
        print(f"{n} distinct plans to simulate -> {args.out}")
        return

    items = {json.loads(l)["id"]: json.loads(l) for l in open(task.DATA / "items.jsonl")}
    defaults = load_defaults(items)
    sim = {}
    for line in open(args.scored):
        s = json.loads(line)
        if "cost" in s:
            sim[(s["item"], plan_key(s["plan"]))] = s
    fallback = {json.loads(l)["id"]: json.loads(l) for l in open(args.fallback)}
    by_item = defaultdict(list)
    for r in rows:
        by_item[r["item"]].append(r)

    out, why = [], Counter()
    st = defaultdict(list)
    for iid, rs in by_item.items():
        d = defaults.get(iid)
        if d is None:
            why["no default"] += 1
            continue
        cands = []
        for r in rs:
            s = sim.get((iid, plan_key(r["plan"]))) if r["plan"] else None
            if s:
                cands.append((r["sample"], r["plan"], s, is_safe(s, d), sv(s["cost"], d)))
        g = next((c for c in cands if c[0] == -1), None)
        safe = [c for c in cands if c[3]]
        best = max(safe, key=lambda c: c[4]) if safe else None
        st["greedy_sv"].append(g[4] if g and g[3] else -1.0)
        st["best_sv"].append(best[4] if best else -1.0)
        st["mean_sample_sv"].append(statistics.mean(c[4] if c[3] else -1.0 for c in cands if c[0] >= 0)
                                    if any(c[0] >= 0 for c in cands) else -1.0)
        if best is None:
            fb = fallback.get(iid)
            if fb is None:
                why["dropped"] += 1
                continue
            plan, cost, src = fb["best_plan"], fb.get("target_cost"), "v8"
        elif g is not None and g[3] and best[4] < g[4] + args.margin / 100:
            plan, cost, src = g[1], g[2]["cost"], "greedy"
        else:
            plan, cost, src = best[1], best[2]["cost"], "sample"
        why[src] += 1
        tsv = sv(cost, d) if cost is not None else None
        if tsv is not None:
            st["target_sv"].append(tsv)
        it = items[iid]
        out.append({"id": iid, "split": it["split"], "work_day": it["work_day"], "best_plan": plan,
                    "target_cost": cost, "default_cost": d["cost"], "source": src})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    summ = {"days": len(out), "sources": dict(why), "margin_pts": args.margin,
            **{k: round(100 * statistics.mean(v), 1) for k, v in st.items()}}
    if not args.no_smoothness:
        r2, per = smoothness(out, items)
        summ["smoothness_r2"], summ["smoothness_per_knob"] = round(r2, 3), per
    print(json.dumps(summ, indent=1))
    Path(str(args.out) + ".summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
