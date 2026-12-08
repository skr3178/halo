"""Singapore carry-over test (8 Dec 2026).

Question: in Kaggle's 30-day runs v7 loses 23% to the default plan in Singapore, while our single-day dev eval says
+28%. Is that carry-over between days (a gap in our single-day eval), or do Kaggle's buildings differ?

For a few dev Singapore buildings and N consecutive days:
  - continuous: one simulator run. Noon of the day before day 1, the default plan runs 12 h (the same warm-up as
    day_sim.run_day); then each day runs 288 steps under that day's plan, switched at midnight. The building's
    temperatures and the PID loop state carry over from day to day, as in Kaggle's 30-day episodes.
  - single: every day run on its own with day_sim.run_day (fresh 12-h default warm-up each day), as in our eval.
Both for v7's plans (greedy, one request at a time, same prompt as the eval) and for the default plan.

    cd <starter kit> && .venv/bin/python /media/skr/storage/kaggle/halo/buildops/analysis/singapore_multiday.py \
        --days 14 --out /media/skr/storage/kaggle/halo/buildops/runs/singapore_multiday
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from eval_plans import ask  # noqa: E402
from plan_space import DEFAULT_PLAN, clip_plan  # noqa: E402

# (scenario dir under scenarios/dev, first day): three constructions, the first day is a Monday.
RUNS = [("dev_001/singapore_3", "2023-07-03"),   # heavy masonry: the longest thermal memory
        ("dev_006/singapore_1", "2023-04-10"),   # glass curtain wall
        ("dev_005/singapore_4", "2023-03-20")]   # light steel frame


def day_item(sc: dict, facts: dict, date: str) -> dict:
    d = dt.date.fromisoformat(date)
    return {"id": f"multiday/{sc['building']}/{sc['preset']}/{date}", "split": "dev", "building": sc["building"],
            "station": sc["station"], "preset": sc["preset"], "config": sc["config"], "date": date,
            "weekday": d.strftime("%A"), "work_day": task.is_work_day(date),
            "holiday": d.weekday() < 5 and not task.is_work_day(date), "facts": facts,
            "weather": task.weather_day(sc["station"], date)}


def _init(kit: str) -> None:
    os.chdir(kit)
    sys.path[:0] = [kit, str(HERE)]


def run_continuous(args: tuple) -> list[dict]:
    """One run over all days; plans[i] is day i's plan. Returns one result per day (same fields as run_day)."""
    config_gin, first_date, plans = args
    import gin
    import numpy as np
    from day_sim import DAY_STEPS, WARMUP_STEPS
    from plan_policy import PlanPolicy
    from sb_meta import create_building_meta_data
    from smart_buildings.smart_control.environment import hybrid_action_environment

    start = dt.datetime.strptime(first_date, "%Y-%m-%d") - dt.timedelta(hours=12)
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config_file(config_gin)
        gin.parse_config(f"start_timestamp = '{start:%Y-%m-%d %H:%M}'")
    env = hybrid_action_environment.HybridActionEnvironment()
    meta = create_building_meta_data(env, Path(config_gin).parent)
    responses = []
    compute = env.reward_function.compute_reward

    def rec(info):
        r = compute(info)
        responses.append(r)
        return r

    env.reward_function.compute_reward = rec
    policy = PlanPolicy(meta, env.action_spec())
    obs, _ = env.reset()
    for _ in range(WARMUP_STEPS):
        obs, _, _, _, _ = env.step(policy.get_action(obs))
    zone_idx = meta["zone_temp_indices"]
    norm = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]
    out = []
    for i, plan in enumerate(plans):
        t0 = time.time()
        policy.set_plan(plan)
        responses.clear()
        rewards, lo, hi = [], 1e9, -1e9
        for _ in range(DAY_STEPS):
            obs, reward, terminated, truncated, _ = env.step(policy.get_action(obs))
            rewards.append(float(reward))
            z = obs[zone_idx] * norm["sample_std"] + norm["sample_mean"]
            lo, hi = min(lo, float(np.min(z))), max(hi, float(np.max(z)))
        part = lambda n: float(np.mean([getattr(r, n) for r in responses[-DAY_STEPS:]]))
        date = (dt.date.fromisoformat(first_date) + dt.timedelta(days=i)).isoformat()
        out.append({"date": date, "plan": policy.plan, "cost": -float(np.mean(rewards)),
                    "comfort": part("normalized_productivity_regret"), "energy": part("normalized_energy_cost"),
                    "carbon": part("normalized_carbon_emission"), "min_zone_k": round(lo, 2), "max_zone_k": round(hi, 2),
                    "seconds": round(time.time() - t0, 1)})
    return out


def run_single(args: tuple) -> dict:
    config_gin, date, plan = args
    from day_sim import run_day
    r = run_day(config_gin, date, plan)
    r.pop("config", None)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--model", default="v7mmerged")
    ap.add_argument("--base-url", default="http://localhost:8011/v1")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scen = {f"{s['building']}/{s['preset']}": s for s in map(json.loads, open(task.DATA / "scenarios.jsonl"))
            if s.get("split") == "dev" and "error" not in s}

    # 1. Plans: one request at a time, greedy (cached in plans.jsonl).
    plans_path = out / "plans.jsonl"
    cached = {json.loads(l)["id"]: json.loads(l) for l in open(plans_path)} if plans_path.exists() else {}
    days = {}
    for key, first in RUNS:
        sc = scen[key]
        facts = task.building_facts(sc)
        days[key] = [day_item(sc, facts, (dt.date.fromisoformat(first) + dt.timedelta(days=i)).isoformat())
                     for i in range(args.days)]
        for it in days[key]:
            if it["id"] in cached:
                continue
            reply = ask(args.base_url, args.model, it, 0, 0.0, 1.0, 1024, False)
            plan, info = task.parse_plan(reply.get("content"))
            cached[it["id"]] = {"id": it["id"], "work_day": it["work_day"], "plan": plan, "info": info,
                                "content": reply.get("content")}
            with open(plans_path, "a") as f:
                f.write(json.dumps(cached[it["id"]]) + "\n")
    print(f"plans ready: {len(cached)}; invalid {sum(c['plan'] is None for c in cached.values())}", flush=True)

    # 2. Simulations: continuous (model, default) per building + every single day (model, default).
    default = clip_plan(DEFAULT_PLAN)
    model_plans = {k: [cached[it["id"]]["plan"] or default for it in v] for k, v in days.items()}
    cont_jobs = []
    for key, first in RUNS:
        cont_jobs.append(((key, "model"), (scen[key]["config"], first, model_plans[key])))
        cont_jobs.append(((key, "default"), (scen[key]["config"], first, [default] * args.days)))
    single_jobs = []
    for key, _ in RUNS:
        for i, it in enumerate(days[key]):
            single_jobs.append(((key, "model", i), (scen[key]["config"], it["date"], model_plans[key][i])))
            single_jobs.append(((key, "default", i), (scen[key]["config"], it["date"], default)))
    kit = str(task.KIT)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(kit,)) as ex:
        cont_f = [(tag, ex.submit(run_continuous, a)) for tag, a in cont_jobs]
        single_f = [(tag, ex.submit(run_single, a)) for tag, a in single_jobs]
        cont = {tag: f.result() for tag, f in cont_f}
        single = {tag: f.result() for tag, f in single_f}
    print(f"simulations done in {time.time() - t0:.0f} s", flush=True)

    rows = []
    for key, _ in RUNS:
        for i, it in enumerate(days[key]):
            cm, cd = cont[(key, "model")][i], cont[(key, "default")][i]
            sm, sd = single[(key, "model", i)], single[(key, "default", i)]
            rows.append({"scenario": key, "date": it["date"], "weekday": it["weekday"], "work_day": it["work_day"],
                         "plan": model_plans[key][i],
                         "cont_model": cm["cost"], "cont_default": cd["cost"],
                         "single_model": sm["cost"], "single_default": sd["cost"],
                         "cont_unsafe": task.is_unsafe(cm, cd), "single_unsafe": task.is_unsafe(sm, sd),
                         "cont_model_parts": [cm["comfort"], cm["energy"], cm["carbon"]],
                         "cont_default_parts": [cd["comfort"], cd["energy"], cd["carbon"]],
                         "cont_model_zone_k": [cm["min_zone_k"], cm["max_zone_k"]],
                         "cont_default_zone_k": [cd["min_zone_k"], cd["max_zone_k"]]})
    with open(out / "days.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    def summ(rs):
        tot = lambda k: sum(r[k] for r in rs)
        mean_sav = lambda m, d: sum(task.score({"cost": r[m], "min_zone_k": 300, "max_zone_k": 300},
                                               {"cost": r[d], "min_zone_k": 300, "max_zone_k": 300})["savings"]
                                    for r in rs) / len(rs)
        return {"days": len(rs),
                "cont_total_savings": round((tot("cont_default") - tot("cont_model")) / tot("cont_default"), 4),
                "single_total_savings": round((tot("single_default") - tot("single_model")) / tot("single_default"), 4),
                "cont_mean_day_savings": round(mean_sav("cont_model", "cont_default"), 4),
                "single_mean_day_savings": round(mean_sav("single_model", "single_default"), 4),
                "cont_days_better": sum(r["cont_model"] < r["cont_default"] for r in rs),
                "single_days_better": sum(r["single_model"] < r["single_default"] for r in rs),
                "cont_unsafe": sum(r["cont_unsafe"] for r in rs), "single_unsafe": sum(r["single_unsafe"] for r in rs),
                "default_cont_vs_single": round((tot("cont_default") - tot("single_default")) / tot("single_default"), 4),
                "model_cont_vs_single": round((tot("cont_model") - tot("single_model")) / tot("single_model"), 4)}

    summary = {k: summ([r for r in rows if r["scenario"] == k]) for k, _ in RUNS}
    summary["all"] = summ(rows)
    summary["work_days"] = summ([r for r in rows if r["work_day"]])
    summary["other_days"] = summ([r for r in rows if not r["work_day"]])
    summary["model"] = args.model
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
