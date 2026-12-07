"""The evaluation the judges run: one command, any OpenAI-compatible server (vLLM), one seed per run.

    python buildops/judge_eval.py --base_url http://localhost:8000/v1 --model <served model> --seed 0 --out <dir>

What it does:
1. Regenerates every scenario of the evaluation set from its building spec with the starter kit's generator
   (bit-identical to the scenarios the results were computed on), into <out>/scenarios.
2. Asks the model for each item's plan (reasoning off by default: --thinking turns it on).
3. Simulates each plan's day in the official simulator, in parallel worker processes.
4. Scores it against the default plan's day (shipped with the item; --recompute_defaults simulates it too).
Writes <out>/rows.jsonl and <out>/summary.json and prints the summary. The headline is mean_savings over all items.

It runs in Halo's public image without installing anything: when the simulator's packages are missing, it puts
the copies shipped in halo_image/ on the path (pure-Python packages plus stand-ins, see halo_image/README.md).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = Path(os.environ.get("BUILDOPS_KIT", "/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit"))


def setup_paths() -> None:
    """Make the simulator importable: the kit, then the shipped packages and stand-ins if the image lacks them."""
    extra = [str(KIT), str(HERE)]
    if importlib.util.find_spec("gin") is None:
        extra = [str(HERE / "halo_image" / "shims"), str(HERE / "halo_image" / "site_packages")] + extra
    for p in reversed(extra):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["PYTHONPATH"] = os.pathsep.join(extra + [os.environ.get("PYTHONPATH", "")])


def _regen(args: tuple) -> str:
    spec, preset, out_base = args
    setup_paths()
    os.chdir(KIT)
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config, load_scenario_from_parts)
    cfg = load_scenario_from_parts(spec, preset, output_base_dir=out_base)
    generate_scenario_from_config(cfg)
    return str(Path(out_base) / Path(spec).stem / preset / "config.gin")


def _init_worker() -> None:
    setup_paths()
    os.chdir(KIT)


def _simulate(args: tuple) -> dict:
    config, date, plan, overrides = args
    from day_sim import run_day
    try:
        return run_day(config, date, plan, overrides or None)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:300]}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(HERE / "eval_data"))
    ap.add_argument("--splits", nargs="+", default=None, help="default: every split in the data file")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--sim_workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--recompute_defaults", action="store_true")
    ap.add_argument("--candidates", type=int, default=1,
                    help="K plans per item; also report best-of-K checked in the simulator (default kept if none beats it)")
    args = ap.parse_args()
    setup_paths()
    import eval_plans
    import task
    from plan_space import DEFAULT_PLAN, clip_plan

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data).resolve()
    items = [json.loads(l) for l in open(data / "items.jsonl")]
    if not args.splits:
        args.splits = sorted({it["split"] for it in items})
    items = [it for it in items if it["split"] in args.splits]
    if args.limit:
        items = items[: args.limit]

    t0 = time.time()
    scen = {}
    for it in items:
        split, building, preset = it["scenario"].split("/")
        scen[it["scenario"]] = (str(data / "buildings" / split / f"{building}.yaml"), preset, str(out / "scenarios" / split))
    with ProcessPoolExecutor(min(args.sim_workers, 16)) as ex:
        configs = dict(zip(scen, ex.map(_regen, scen.values())))
    for it in items:
        it["config"] = configs[it["scenario"]]
    regen_s = time.time() - t0

    t0 = time.time()
    K = max(1, args.candidates)
    reqs = [(i, j) for i in range(len(items)) for j in range(K)]
    with ThreadPoolExecutor(args.concurrency) as ex:
        flat = list(ex.map(lambda p: eval_plans.ask(args.base_url, args.model, items[p[0]],
                                                    args.seed * 100_003 + p[0] + p[1] * 7_919, args.temperature,
                                                    args.top_p, args.max_tokens, args.thinking), reqs))
    gen_s = time.time() - t0
    cand_replies = [flat[i * K:(i + 1) * K] for i in range(len(items))]
    cand_parsed = [[task.parse_plan(r.get("content")) for r in rs] for rs in cand_replies]
    replies = [rs[0] for rs in cand_replies]
    parsed = [ps[0] for ps in cand_parsed]

    default_plan = clip_plan(DEFAULT_PLAN)
    jobs, owners = [], []
    for i, it in enumerate(items):
        seen = set()
        for plan, _ in cand_parsed[i]:
            key = eval_plans.plan_key(plan) if plan is not None else None
            if plan is not None and key != eval_plans.DEFAULT_KEY and key not in seen:
                seen.add(key)
                jobs.append((it["config"], it["date"], plan, it.get("overrides"))); owners.append(("plan", (i, key)))
        if args.recompute_defaults or not it.get("default"):
            jobs.append((it["config"], it["date"], default_plan, it.get("overrides"))); owners.append(("default", i))
    t0 = time.time()
    with ProcessPoolExecutor(args.sim_workers, initializer=_init_worker) as ex:
        sims = list(ex.map(_simulate, jobs))
    sim_s = time.time() - t0
    plan_res, def_res = {}, {i: it["default"] for i, it in enumerate(items) if it.get("default")}
    for (kind, key), r in zip(owners, sims):
        (plan_res if kind == "plan" else def_res)[key] = r

    rows, bok_rows = [], []
    for i, (it, reply, (plan, info)) in enumerate(zip(items, replies, parsed)):
        d = def_res[i]
        r = plan_res.get((i, eval_plans.plan_key(plan)), d) if plan is not None else d
        if "error" in r:
            r, info = d, dict(info, sim_error=True)
        row = {"id": it["id"], "split": it["split"], "work_day": it["work_day"],
               "note": (it.get("note") or {}).get("type"), **info, "plan": plan, "cost": r["cost"],
               "default_cost": d["cost"], "min_zone_k": r["min_zone_k"], **task.score(r, d), "reply": reply}
        if K > 1:
            # Best of K, as an operator would pick it: simulate every candidate, keep the cheapest one that is not
            # unsafe, and keep the default plan if none beats it.
            options = [(d, None)]
            for p, _ in cand_parsed[i]:
                res = plan_res.get((i, eval_plans.plan_key(p))) if p is not None else None
                if res is not None and "error" not in res and not task.is_unsafe(res, d):
                    options.append((res, p))
            best, best_plan = min(options, key=lambda o: o[0]["cost"])
            row["candidates"] = [p for p, _ in cand_parsed[i]]
            row["best_of_k"] = {"plan": best_plan, "cost": best["cost"], **task.score(best, d)}
            bok_rows.append({**row, **row["best_of_k"], "plan": best_plan, "valid": True})
        rows.append(row)

    def summarize_all(rs):
        out = eval_plans.summarize(rs)
        for split in args.splits:
            out[split] = eval_plans.summarize([r for r in rs if r["split"] == split])
        out["plain"] = eval_plans.summarize([r for r in rs if not r["note"]])
        out["notes"] = eval_plans.summarize([r for r in rs if r["note"]]) if any(r["note"] for r in rs) else None
        return out

    summary = summarize_all(rows)
    if K > 1:
        summary["best_of_k"] = {"k": K, **summarize_all(bok_rows)}
    summary.update({"model": args.model, "seed": args.seed, "thinking": args.thinking, "regen_s": round(regen_s),
                    "generation_s": round(gen_s), "simulation_s": round(sim_s), "simulations": len(jobs),
                    "sim_workers": args.sim_workers})
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
