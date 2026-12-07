"""Add more training days to every train building (same scenarios, new dates), appended to items.jsonl.

    cd <starter kit> && .venv/bin/python /media/skr/storage/kaggle/halo/buildops/more_items.py --per-scenario 6
then  python3 buildops/notes.py  (adds note variants for the new items) and search them:
    modal run buildops/modal_search.py --splits train --out search_more.jsonl --only-new
New dates come from the train pool (days of the year not divisible by 4) and skip dates the scenario already has.
Idempotent: a second run with the same arguments adds nothing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-scenario", type=int, default=6)
    ap.add_argument("--tag", default="more1")
    args = ap.parse_args()
    path = task.DATA / "items.jsonl"
    items = [json.loads(l) for l in open(path)]
    have = {it["id"] for it in items}
    used: dict[str, set] = {}
    for it in items:
        used.setdefault(it["config"], set()).add(it["date"])
    scenarios = [json.loads(l) for l in open(task.DATA / "scenarios.jsonl")]
    scenarios = [s for s in scenarios if "error" not in s and s["split"] == "train"]
    pool = [d for d in range(2, 365) if d % 4 != 0]
    new = []
    for sc in scenarios:
        r = random.Random(f"{args.tag}:{sc['config']}")
        dates = [(dt.date(2023, 1, 1) + dt.timedelta(days=d - 1)).isoformat() for d in pool]
        dates = [d for d in dates if d not in used.get(sc["config"], set())]
        picked = sorted(r.sample(dates, args.per_scenario))
        facts = task.building_facts(sc)
        for date in picked:
            d = dt.date.fromisoformat(date)
            it = {"id": f"{sc['split']}/{sc['building']}/{sc['preset']}/{date}", "split": "train",
                  "building": sc["building"], "station": sc["station"], "preset": sc["preset"], "config": sc["config"],
                  "date": date, "weekday": d.strftime("%A"), "work_day": task.is_work_day(date),
                  "holiday": d.weekday() < 5 and not task.is_work_day(date), "facts": facts,
                  "weather": task.weather_day(sc["station"], date), "batch": args.tag}
            if it["id"] not in have:
                new.append(it)
                have.add(it["id"])
    with open(path, "a") as f:
        for it in new:
            f.write(json.dumps(it) + "\n")
    print(f"added {len(new)} train items ({sum(i['work_day'] for i in new)} working days) from {len(scenarios)} scenarios")


if __name__ == "__main__":
    main()
