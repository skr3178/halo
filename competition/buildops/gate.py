"""Gate test: do the plan knobs move the day's cost enough to be worth training a model on?

For each item, score the default plan and N random plans in the official simulator, then report the best
random plan's gain over the default. Run from the starter kit's root with its Python:
    .venv/bin/python /path/to/buildops/gate.py --plans 31 --jobs 32 --out gate.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))

from plan_space import DEFAULT_PLAN, random_plan  # noqa: E402
import random  # noqa: E402

SCEN = "smart_buildings/training_scenarios"
ITEMS = [  # one weekday per climate, each inside its scenario's season
    (f"{SCEN}/building_train_1/fairbanks_1/config.gin", "2023-01-11"),
    (f"{SCEN}/building_train_8/atlanta_1/config.gin", "2023-02-01"),
    (f"{SCEN}/building_train_2/phoenix_6/config.gin", "2023-09-06"),
    (f"{SCEN}/building_train_7/singapore_6/config.gin", "2023-09-13"),
    (f"{SCEN}/building_train_4/denver_2/config.gin", "2023-03-08"),
]


def work(task):
    from day_sim import run_day
    config, date, plan = task
    return run_day(config, date, plan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", type=int, default=31)
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--out", default="gate.jsonl")
    args = ap.parse_args()
    rng = random.Random(0)
    tasks = []
    for config, date in ITEMS:
        tasks.append((config, date, dict(DEFAULT_PLAN)))
        tasks += [(config, date, random_plan(rng)) for _ in range(args.plans)]
    with ProcessPoolExecutor(args.jobs) as pool, open(args.out, "w") as out:
        results = []
        for r in pool.map(work, tasks):
            results.append(r)
            out.write(json.dumps(r) + "\n")
            out.flush()
    for config, date in ITEMS:
        rs = [r for r in results if r["config"] == config and r["date"] == date]
        base, best = rs[0], min(rs[1:], key=lambda r: r["cost"])
        better = sum(r["cost"] < base["cost"] for r in rs[1:])
        name = "/".join(config.split("/")[-3:-1])
        print(f"{name} {date}: default cost {base['cost']:.5f} (comfort {base['comfort']:.4f}, energy {base['energy']:.4f}, "
              f"carbon {base['carbon']:.4f}); best of {len(rs)-1} random {best['cost']:.5f} = {100*(1-best['cost']/base['cost']):.1f}% lower; "
              f"{better} random plans beat the default; worst {max(r['cost'] for r in rs[1:]):.5f}; {base['seconds']} s per run")
        print("   best plan:", best["plan"], "min zone K:", best["min_zone_k"])


if __name__ == "__main__":
    main()
