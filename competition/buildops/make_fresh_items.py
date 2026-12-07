"""Make evaluation items nobody has seen: new buildings from a seed, on days no training item uses.

    python buildops/make_fresh_items.py --seed 7 --buildings 4 --out /tmp/fresh7
    python buildops/judge_eval.py --data /tmp/fresh7 --model <served model> --out /tmp/fresh7_run

What it does:
1. Draws `--buildings` new building specs with the same sampler as our splits (gen_buildings.sample_building),
   from a seed range no split uses (train 100k+, dev 200k+, test 300k+, fresh 400k+; here 1,000,000 + seed*100,000),
   each at one weather station drawn from `--stations`, and builds its scenario with the starter kit's generator.
2. Picks `--dates` days per building from the days of 2023 that training never uses (day of year divisible by 4),
   spread over the year.
3. Gives about `--notes-share` of the items an operator-note twin (half of them in the held-out phrasings).
Writes <out>/items.jsonl and <out>/buildings/<split>/*.yaml in the format judge_eval.py reads. The items carry no
default-plan result, so judge_eval.py simulates the default day for each item itself.

Runs in Halo's public image like judge_eval.py (same shipped packages), or in the starter kit's environment.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import judge_eval

ALL_STATIONS = ["atlanta", "denver", "fairbanks", "phoenix", "singapore", "minneapolis"]


def _build(args: tuple) -> dict:
    """One building: sample a spec, generate its scenario; a floor plan the generator refuses gets the next seed."""
    split, index, first_seed, stations, out = args
    judge_eval.setup_paths()
    os.chdir(judge_eval.KIT)
    import yaml
    from gen_buildings import sample_building
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config, load_scenario_from_parts)
    name, last = f"{split}_{index:03d}", ""
    for attempt in range(20):
        building = sample_building(name, first_seed + index + attempt * 1000)
        r = random.Random(building["seed"])
        station = r.choice(stations)
        preset = f"{station}_{r.randint(1, 8)}"
        spec = Path(out) / "buildings" / split / f"{name}.yaml"
        spec.parent.mkdir(parents=True, exist_ok=True)
        spec.write_text(yaml.safe_dump(building, sort_keys=False))
        try:
            cfg = load_scenario_from_parts(str(spec), preset, output_base_dir=str(Path(out) / "scenarios" / split))
            generate_scenario_from_config(cfg)
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:200]}"
            shutil.rmtree(Path(out) / "scenarios" / split / name, ignore_errors=True)
            continue
        return {"split": split, "building": name, "seed": building["seed"], "station": station, "preset": preset,
                "spec": str(spec), "config": str(Path(out) / "scenarios" / split / name / preset / "config.gin")}
    return {"split": split, "building": name, "error": last}


def pick_dates(key: str, n: int) -> list[str]:
    """n days of 2023 spread over the year, from the days training never uses (day of year divisible by 4)."""
    r = random.Random(key)
    pool = [d for d in range(2, 365) if d % 4 == 0]
    size = len(pool) / n
    days = [r.choice(pool[int(i * size): int((i + 1) * size)]) for i in range(n)]
    return [(dt.date(2023, 1, 1) + dt.timedelta(days=d - 1)).isoformat() for d in days]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--buildings", type=int, default=4)
    ap.add_argument("--dates", type=int, default=4, help="days per building")
    ap.add_argument("--stations", nargs="+", default=ALL_STATIONS)
    ap.add_argument("--notes-share", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not 0 <= args.seed < 1000 or not 1 <= args.buildings <= 100:
        raise SystemExit("--seed must be 0-999 and --buildings 1-100")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    judge_eval.setup_paths()
    import notes
    import task

    split = f"new{args.seed}"
    first_seed = 1_000_000 + args.seed * 100_000
    with ProcessPoolExecutor(args.workers) as ex:
        scenarios = list(ex.map(_build, [(split, i, first_seed, args.stations, str(out)) for i in range(args.buildings)]))
    failed = [s for s in scenarios if "error" in s]
    items = []
    for sc in scenarios:
        if "error" in sc:
            continue
        facts = task.building_facts(sc, spec_path=sc["spec"])
        for date in pick_dates(f"{args.seed}/{sc['building']}/{sc['preset']}", args.dates):
            d = dt.date.fromisoformat(date)
            item = {"id": f"{split}/{sc['building']}/{sc['preset']}/{date}", "split": split,
                    "building": sc["building"], "station": sc["station"], "preset": sc["preset"], "date": date,
                    "weekday": d.strftime("%A"), "work_day": task.is_work_day(date),
                    "holiday": d.weekday() < 5 and not task.is_work_day(date), "facts": facts,
                    "weather": task.weather_day(sc["station"], date),
                    "scenario": f"{split}/{sc['building']}/{sc['preset']}"}
            items.append(item)
            rng = random.Random("note:" + item["id"])
            if rng.random() < args.notes_share:
                twin = notes.make_note(item, rng)
                if twin:
                    items.append(twin)
    with open(out / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    n_notes = sum("note" in it for it in items)
    print(f"{len(items)} items ({len(items) - n_notes} plain, {n_notes} with a note) on {len(scenarios) - len(failed)} "
          f"new buildings (seeds {first_seed}+) -> {out}/items.jsonl" + (f"; {len(failed)} buildings failed: {failed}" if failed else ""))


if __name__ == "__main__":
    main()
