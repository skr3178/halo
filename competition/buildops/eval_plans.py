"""Score a model on building-day items: ask it for plans, simulate each day, compare with the default plan.

    cd <starter kit> && .venv/bin/python /media/skr/storage/kaggle/halo/buildops/eval_plans.py \
        --split dev --model nano4b --base-url http://localhost:8011/v1 --seed 0 --out runs/eval/base_dev_s0

The model is reached through any OpenAI-compatible server (vLLM). An invalid reply counts as the default plan
(what a building would run if the planner failed: savings 0) and is reported in the invalid rate. The default
plan's day is taken from the teacher search's results when present (the simulator is deterministic), otherwise
simulated.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from plan_space import DEFAULT_PLAN, clip_plan  # noqa: E402


def plan_key(plan: dict) -> str:
    return json.dumps(plan, sort_keys=True)


DEFAULT_KEY = plan_key(clip_plan(DEFAULT_PLAN))


def ask(base_url: str, model: str, item: dict, seed: int, temperature: float, top_p: float, max_tokens: int,
        thinking: bool, timeout: float = 600) -> dict:
    body = {"model": model, "messages": task.messages(item), "temperature": temperature, "top_p": top_p,
            "max_tokens": max_tokens, "seed": seed, "chat_template_kwargs": {"enable_thinking": thinking}}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("EVAL_API_KEY"):  # a hosted OpenAI-compatible endpoint (the Baseten baselines); unset for vLLM
        headers["Authorization"] = "Bearer " + os.environ["EVAL_API_KEY"]
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers=headers)
    t0 = time.time()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = json.loads(resp.read())
            msg = out["choices"][0]["message"]
            return {"content": msg.get("content"), "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
                    "finish": out["choices"][0].get("finish_reason"), "tokens": out.get("usage", {}).get("completion_tokens"),
                    "seconds": round(time.time() - t0, 1)}
        except Exception as e:  # server hiccup: retry, then record the failure
            err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    return {"content": None, "error": err}


def _init_worker(kit: str) -> None:
    os.chdir(kit)
    sys.path[:0] = [kit, str(HERE)]


def _simulate(args: tuple) -> dict:
    config, date, plan, overrides = args
    from day_sim import run_day
    try:
        return run_day(config, date, plan, overrides or None)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:300]}"}


def known_defaults(search_path: Path) -> dict[str, dict]:
    """Default-plan days from every runs/search*.jsonl next to `search_path`."""
    out = {}
    for path in sorted(search_path.parent.glob("search*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if "cost" in r and plan_key(r["plan"]) == DEFAULT_KEY:
                out[r["item"]] = r
    return out


def summarize(rows: list[dict]) -> dict:
    def mean(xs):
        xs = list(xs)
        return round(statistics.mean(xs), 4) if xs else None
    work = [r for r in rows if r["work_day"]]
    return {
        "n": len(rows),
        "valid_rate": mean(r["valid"] for r in rows),
        "complete_rate": mean(r.get("complete", False) for r in rows),
        "mean_savings": mean(r["savings"] for r in rows),
        "mean_savings_work_days": mean(r["savings"] for r in work),
        "mean_savings_other_days": mean(r["savings"] for r in rows if not r["work_day"]),
        "unsafe_rate": mean(r["unsafe"] for r in rows),
        "mean_cost": mean(r["cost"] for r in rows),
        "mean_default_cost": mean(r["default_cost"] for r in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(task.DATA / "items.jsonl"))
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--kind", choices=["all", "plain", "notes"], default="all")
    ap.add_argument("--base-url", default="http://localhost:8011/v1")
    ap.add_argument("--model", default="nano4b")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--sim-workers", type=int, default=12)
    ap.add_argument("--kit", default=str(task.KIT))
    ap.add_argument("--search", default=str(HERE / "runs" / "search.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates", type=int, default=1,
                    help="K plans per item; also report best-of-K checked in the simulator (default plan kept if none beats it)")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.items)]
    items = [it for it in items if it["split"] == args.split]
    if args.kind != "all":
        items = [it for it in items if ("note" in it) == (args.kind == "notes")]
    if args.limit:
        items = items[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    K = max(1, args.candidates)
    reqs = [(i, j) for i in range(len(items)) for j in range(K)]
    with ThreadPoolExecutor(args.concurrency) as ex:
        flat = list(ex.map(lambda p: ask(args.base_url, args.model, items[p[0]], args.seed * 100_003 + p[0] + p[1] * 7_919,
                                         args.temperature, args.top_p, args.max_tokens, args.thinking), reqs))
    gen_s = time.time() - t0
    cand_replies = [flat[i * K:(i + 1) * K] for i in range(len(items))]
    cand_parsed = [[task.parse_plan(r.get("content")) for r in rs] for rs in cand_replies]
    replies = [rs[0] for rs in cand_replies]
    parsed = [ps[0] for ps in cand_parsed]

    defaults = known_defaults(Path(args.search))
    jobs, owners = [], []
    for i, it in enumerate(items):
        seen = set()
        for plan, info in cand_parsed[i]:
            if plan is not None and plan_key(plan) != DEFAULT_KEY and plan_key(plan) not in seen:
                seen.add(plan_key(plan))
                jobs.append((it["config"], it["date"], plan, it.get("overrides"))); owners.append(("plan", (i, plan_key(plan))))
        if it["id"] not in defaults:
            jobs.append((it["config"], it["date"], clip_plan(DEFAULT_PLAN), it.get("overrides"))); owners.append(("default", i))
    t1 = time.time()
    with ProcessPoolExecutor(args.sim_workers, initializer=_init_worker, initargs=(args.kit,)) as ex:
        sims = list(ex.map(_simulate, jobs))
    sim_s = time.time() - t1
    plan_results, default_results = {}, {it["id"]: defaults[it["id"]] for it in items if it["id"] in defaults}
    for (kind, i), res in zip(owners, sims):
        (plan_results if kind == "plan" else default_results)[i if kind == "plan" else items[i]["id"]] = res

    rows = []
    bok_rows = []
    for i, (it, reply, (plan, info)) in enumerate(zip(items, replies, parsed)):
        default = default_results[it["id"]]
        result = plan_results.get((i, plan_key(plan)), default) if plan is not None else default
        if "error" in result:
            result = default
            info = dict(info, sim_error=True)
        sc = task.score(result, default)
        row = {"id": it["id"], "work_day": it["work_day"], "note": (it.get("note") or {}).get("type"),
               **{k: v for k, v in info.items()},
               "plan": plan, "cost": result["cost"], "default_cost": default["cost"],
               "min_zone_k": result["min_zone_k"], **sc, "reply": reply}
        if K > 1:
            # Best of K as an operator would pick it: simulate every candidate, keep the cheapest one that is not
            # unsafe, and keep the default plan if none beats it.
            options = [(default, None)]
            for p, _ in cand_parsed[i]:
                r = plan_results.get((i, plan_key(p))) if p is not None else None
                if r is not None and "error" not in r and not task.is_unsafe(r, default):
                    options.append((r, p))
            best, best_plan = min(options, key=lambda o: o[0]["cost"])
            row["candidates"] = [p for p, _ in cand_parsed[i]]
            row["best_of_k"] = {"plan": best_plan, "cost": best["cost"], **task.score(best, default)}
            bok_rows.append({**row, **row["best_of_k"], "plan": best_plan, "valid": True})
        rows.append(row)
    summary = summarize(rows)
    summary["plain"] = summarize([r for r in rows if not r["note"]])
    summary["notes"] = summarize([r for r in rows if r["note"]]) if any(r["note"] for r in rows) else None
    if K > 1:
        summary["best_of_k"] = {"k": K, **summarize(bok_rows),
                                "plain": summarize([r for r in bok_rows if not r["note"]]),
                                "notes": summarize([r for r in bok_rows if r["note"]]) if any(r["note"] for r in bok_rows) else None}
    summary.update({"split": args.split, "kind": args.kind, "model": args.model, "seed": args.seed, "thinking": args.thinking,
                    "temperature": args.temperature, "generation_s": round(gen_s), "simulation_s": round(sim_s),
                    "simulations": len(jobs)})
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
