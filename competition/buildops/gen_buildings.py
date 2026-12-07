"""Generate the buildings for every split, and their scenario folders, with the starter kit's own generators.

Splits never share a building: each split draws building seeds from its own range. The fresh split uses only
Minneapolis, a weather station the competition does not use, so no train, dev or test item sees it.

Run from the starter kit's root with its environment:
    .venv/bin/python /media/skr/storage/kaggle/halo/buildops/gen_buildings.py --splits train dev test fresh
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

DATA = Path("/media/skr/storage/kaggle/halo/scratch/buildops_data")
STATIONS = ["atlanta", "denver", "fairbanks", "phoenix", "singapore"]
SPLITS = {  # split: (first seed, number of buildings, stations)
    "train": (100_000, 48, STATIONS),
    "dev": (200_000, 8, STATIONS),
    "test": (300_000, 10, STATIONS),
    "fresh": (400_000, 8, ["minneapolis"]),
}
CONSTRUCTIONS = ["heavy_masonry", "medium_concrete", "light_steel_frame", "curtain_wall"]


def sample_building(name: str, seed: int) -> dict:
    """One building spec, inside the range of the shipped buildings but capped in size, so a day simulates in
    about 10-20 s. The schedule and set points vary, so the default plan fits some buildings better than others."""
    r = random.Random(seed)
    while True:
        floors = r.choice([1, 2, 2, 3])
        width, height = r.randint(200, 340), r.randint(140, 230)
        if 60_000 <= width * height * floors <= 170_000:
            break
    min_room = r.randint(24, 36)
    heat_day = r.choice([293.0, 294.0, 294.0, 295.0])
    cool_day = heat_day + r.choice([2.0, 3.0, 3.0, 4.0])
    return {
        "name": name,
        "seed": seed,
        "floor_plan": {
            "width": width, "height": height, "num_floors": floors,
            "min_room_size": min_room, "max_room_size": int(round(min_room * r.uniform(1.35, 1.5))),
            "building_shape": "composite" if r.random() < 0.8 else "rectangle",
            "shape_ratio": round(r.uniform(0.29, 0.39), 4),
            "composite_coverage": round(r.uniform(0.62, 0.82), 4),
            "composite_style": "architectural",
        },
        "ahu": {"num_ahus": r.randint(2, 6), "max_zones_per_ahu": 10},
        "construction": r.choice(CONSTRUCTIONS),
        "setpoint_schedule": {
            "morning_start_hour": r.choice([5, 6, 6, 7, 8]),
            "evening_start_hour": r.choice([17, 18, 19, 19, 20, 21]),
            "heating_setpoint_day": heat_day,
            "cooling_setpoint_day": cool_day,
            "heating_setpoint_night": heat_day - r.choice([3.0, 5.0, 5.0, 7.0]),
            "cooling_setpoint_night": cool_day + r.choice([1.0, 2.0, 3.0]),
        },
        "simulation": {"occupants_per_zone": r.choice([1, 2, 2, 3])},
    }


def make_scenario(split: str, building: dict, station: str, preset: str) -> dict:
    """Write the building YAML and generate one scenario folder. A seed whose floor plan has a sliver room is
    refused by the generator; the caller then tries the next seed."""
    sys.path.insert(0, ".")
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config, load_scenario_from_parts)

    bdir = DATA / "buildings" / split
    bdir.mkdir(parents=True, exist_ok=True)
    byaml = bdir / f"{building['name']}.yaml"
    byaml.write_text(yaml.safe_dump(building, sort_keys=False))
    t0 = time.time()
    cfg = load_scenario_from_parts(str(byaml), preset, output_base_dir=str(DATA / "scenarios" / split))
    generate_scenario_from_config(cfg)
    out = DATA / "scenarios" / split / building["name"] / preset
    return {"split": split, "building": building["name"], "seed": building["seed"], "station": station,
            "preset": preset, "config": str(out / "config.gin"), "seconds": round(time.time() - t0, 1)}


def building_job(split: str, index: int, first_seed: int, stations: list[str]) -> list[dict]:
    seed = first_seed + index
    for attempt in range(20):
        name = f"{split}_{index:03d}"
        building = sample_building(name, seed + attempt * 1000)
        r = random.Random(building["seed"])
        rows = []
        try:
            for station in stations:
                rows.append(make_scenario(split, building, station, f"{station}_{r.randint(1, 8)}"))
            for row in rows:
                row["attempts"] = attempt + 1
            return rows
        except Exception as e:  # sliver room or similar: remove this attempt's folders, then the next seed
            last = f"{type(e).__name__}: {str(e)[:200]}"
            shutil.rmtree(DATA / "scenarios" / split / name, ignore_errors=True)
    return [{"split": split, "building": f"{split}_{index:03d}", "error": last}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--limit", type=int, default=None, help="buildings per split, for a quick test")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    jobs = []
    for split in args.splits:
        first, n, stations = SPLITS[split]
        jobs += [(split, i, first, stations) for i in range(min(n, args.limit or n))]
    out_path = DATA / "scenarios.jsonl"
    done = 0
    with ProcessPoolExecutor(args.workers) as ex, open(out_path, "a") as out:
        futures = [ex.submit(building_job, *j) for j in jobs]
        for f in as_completed(futures):
            for row in f.result():
                out.write(json.dumps(row) + "\n")
                out.flush()
            done += 1
            print(f"{done}/{len(jobs)} buildings", row.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
