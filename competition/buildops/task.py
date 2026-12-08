"""The task, version 1: items, the building card, the prompt, plan parsing and scoring.

An item is one building, at one weather station, on one date. The model reads the building card and the day's
weather and replies with a plan: ten settings that adjust the building's default schedule and control loops
(plan_space.KNOBS). The official simulator runs the day under that plan; the item's score is how much lower the
day's cost is than under the default plan.

Plain Python plus numpy/pandas/yaml: no simulator imports, so the eval and data scripts can use it anywhere.
"""
from __future__ import annotations

import datetime as dt
import functools
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from plan_space import DEFAULT_PLAN, KNOBS, clip_plan

DATA = Path(os.environ.get("BUILDOPS_DATA", "/media/skr/storage/kaggle/halo/scratch/buildops_data"))
_VENDORED_KIT = Path(__file__).resolve().parent / "third_party" / "starter-kit"  # in the submission repo
KIT = Path(os.environ.get("BUILDOPS_KIT") or (_VENDORED_KIT if (_VENDORED_KIT / "smart_buildings").exists()
                                             else "/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit"))
WEATHER_CSV = KIT / "smart_buildings/weather/csv"
CELL_M2 = 0.2 * 0.2  # one control volume is 20 cm x 20 cm
DATES_PER_SCENARIO = {"train": 4, "dev": 2, "test": 2, "fresh": 4}
STATION_NAMES = {"atlanta": "Atlanta, USA", "denver": "Denver, USA", "fairbanks": "Fairbanks, Alaska, USA",
                 "phoenix": "Phoenix, USA", "singapore": "Singapore", "minneapolis": "Minneapolis, USA"}
CONSTRUCTION_TEXT = {
    "heavy_masonry": "heavy masonry (thick walls, slow to heat or cool, long thermal memory)",
    "medium_concrete": "medium concrete (moderate thermal mass)",
    "light_steel_frame": "light steel frame with insulated panels (light, responds quickly)",
    "curtain_wall": "glass curtain wall (leaky, almost no thermal mass, follows the weather closely)",
}
UNSAFE_MIN_K = 283.15   # any zone below 10 C during the day
UNSAFE_MAX_K = 305.15   # any zone above 32 C during the day
UNSAFE_COST_RATIO = 2.0  # or a day that costs more than twice the default plan's day (plus COST_FLOOR)
COST_FLOOR = 0.005  # savings are divided by max(default cost, this): on a weekend the default day can cost 0

SYSTEM_PROMPT = """You are the operations planner for a commercial building's heating, ventilation and air conditioning (HVAC). Each evening you set the plan for the next day: ten settings that adjust the building's default schedule and control loops.

A building simulator scores the day in 5-minute steps. The cost is 60% occupant comfort (productivity lost when occupied rooms are outside the comfort band), 20% energy cost and 20% carbon. A good plan keeps people comfortable while they are in the building and spends as little energy as possible when they are not. The heating and cooling only change the rooms slowly, so starting early or late, and how far the building drifts at night, matter.

Settings (JSON key: allowed range. Meaning):
- occ_start_shift_h: integer -4 to 3. Hours added to the schedule's morning start of occupied mode (negative = start earlier).
- occ_end_shift_h: integer -4 to 2. Hours added to the schedule's evening end of occupied mode.
- occ_heat_offset_k: -1.0 to 2.0. Occupied heating set point = occupied band low + this (kelvin).
- occ_cool_offset_k: -2.0 to 1.0. Occupied cooling set point = occupied band high + this (kelvin).
- night_heat_offset_k: -6.0 to 3.0. Unoccupied heating set point = unoccupied band low + this (kelvin).
- night_cool_offset_k: -1.0 to 7.0. Unoccupied cooling set point = unoccupied band high + this (kelvin).
- hot_water_level: -1.0 to 1.0. Boiler supply-water temperature while heating (1 = hottest).
- recirculation: -1.0 to 1.0. How much return air is reused (1 = as much as allowed; lower = more outdoor air).
- fan_cap: -0.5 to 1.0. Upper limit of the supply-fan pressure command (lower saves fan energy but limits airflow).
- gain: 0.2 to 1.5. How strongly the air handlers react to a temperature error.

Some days come with a note from the building's operator. A note describes tomorrow (who comes in, prices, priorities) and can change what the best plan is.

Occupied mode runs on weekdays only. The default plan is:
DEFAULT_PLAN_JSON

Reply with the plan as one JSON object with all ten keys, and nothing else.""".replace(
    "DEFAULT_PLAN_JSON", json.dumps(DEFAULT_PLAN))


# ---------------------------------------------------------------- items

@functools.lru_cache(maxsize=None)
def _weather(station: str) -> pd.DataFrame:
    w = pd.read_csv(WEATHER_CSV / f"{station}.csv")
    w["t"] = pd.to_datetime(w["Time"], format="%Y%m%d-%H%M")
    return w.set_index("t")


def weather_day(station: str, date: str) -> dict[str, Any]:
    """The day's hourly outdoor weather, on the building's clock (the simulator uses the CSV row for hour h at
    the building's hour h)."""
    w = _weather(station)
    day = w.loc[pd.Timestamp(date): pd.Timestamp(date) + pd.Timedelta(hours=23)]
    temps = [round(float(x), 1) for x in day["TempC"]]
    return {"hourly_c": temps, "low_c": min(temps), "high_c": max(temps),
            "humidity_pct": round(float(day["Humidity"].mean())), "wind_kmh": round(float(day["WindspeedKmph"].mean()))}


def _gin_value(text: str, name: str) -> str:
    m = re.search(rf"^{name}\s*=\s*(.+)$", text, re.M)
    return m.group(1).strip().strip("'\"") if m else ""


def building_facts(scenario: dict[str, Any], spec_path: str | Path | None = None) -> dict[str, Any]:
    from scipy import ndimage

    spec = yaml.safe_load(open(spec_path or DATA / "buildings" / scenario["split"] / f"{scenario['building']}.yaml"))
    sdir = Path(scenario["config"]).parent
    gin_text = open(scenario["config"]).read()
    zone_map = np.load(sdir / "zone_map.npy")
    floor_plan = np.load(sdir / "floor_plan.npy")
    _, rooms = ndimage.label(zone_map == 0, structure=ndimage.generate_binary_structure(2, 1))
    sched = spec["setpoint_schedule"]
    return {
        "floors": spec["floor_plan"]["num_floors"],
        "floor_area_m2": int(round(float((floor_plan == 0).sum()) * CELL_M2, -1)),
        "rooms": int(rooms),
        "air_handlers": spec["ahu"]["num_ahus"],
        "construction": spec["construction"],
        "occupants_per_room": spec["simulation"]["occupants_per_zone"],
        "arrive_h": (int(_gin_value(gin_text, "earliest_expected_arrival_hour")),
                     int(_gin_value(gin_text, "latest_expected_arrival_hour"))),
        "leave_h": (int(_gin_value(gin_text, "earliest_expected_departure_hour")),
                    int(_gin_value(gin_text, "latest_expected_departure_hour"))),
        "occupied_from_h": sched["morning_start_hour"], "occupied_to_h": sched["evening_start_hour"],
        "occupied_band_k": (sched["heating_setpoint_day"], sched["cooling_setpoint_day"]),
        "unoccupied_band_k": (sched["heating_setpoint_night"], sched["cooling_setpoint_night"]),
    }


def _pick_dates(split: str, key: str) -> list[str]:
    """Spread over the year. Train dates and evaluation dates never coincide: evaluation splits use days of the
    year divisible by 4, train uses the rest. Day 2 to 364, so the 12-hour warm-up and the day fit in 2023."""
    r = random.Random(key)
    n = DATES_PER_SCENARIO[split]
    pool = [d for d in range(2, 365) if (d % 4 == 0) == (split != "train")]
    chunks = np.array_split(np.array(pool), n)
    days = [int(r.choice(list(c))) for c in chunks]
    return [(dt.date(2023, 1, 1) + dt.timedelta(days=d - 1)).isoformat() for d in days]


def is_work_day(date: str) -> bool:
    import holidays
    d = dt.date.fromisoformat(date)
    return d.weekday() < 5 and d not in holidays.US(years=d.year)


def make_items(scenarios: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for sc in scenarios:
        facts = building_facts(sc)
        for date in _pick_dates(sc["split"], sc["config"]):
            d = dt.date.fromisoformat(date)
            items.append({
                "id": f"{sc['split']}/{sc['building']}/{sc['preset']}/{date}",
                "split": sc["split"], "building": sc["building"], "station": sc["station"], "preset": sc["preset"],
                "config": sc["config"], "date": date, "weekday": d.strftime("%A"), "work_day": is_work_day(date),
                "holiday": d.weekday() < 5 and not is_work_day(date),
                "facts": facts, "weather": weather_day(sc["station"], date),
            })
    return items


# ---------------------------------------------------------------- prompt

def building_card(item: dict[str, Any]) -> str:
    f, w = item["facts"], item["weather"]
    day_kind = ("a public holiday: nobody comes in, but the schedule still runs occupied mode" if item["holiday"]
                else "a working day" if item["work_day"] else "a weekend day: nobody comes in")
    hours = " ".join(f"{h:02d}h {t:g}" for h, t in enumerate(w["hourly_c"]))
    return "\n".join([
        "BUILDING",
        f"- {f['floors']} floor(s), {f['floor_area_m2']:,} m2 of floor area, {f['rooms']} rooms, {f['air_handlers']} air handlers.",
        f"- Construction: {CONSTRUCTION_TEXT[f['construction']]}.",
        f"- {f['occupants_per_room']} occupant(s) per room. On working days people arrive between {f['arrive_h'][0]:02d}:00 and {f['arrive_h'][1]:02d}:00 and leave between {f['leave_h'][0]:02d}:00 and {f['leave_h'][1]:02d}:00.",
        f"- Schedule: occupied mode from {f['occupied_from_h']:02d}:00 to {f['occupied_to_h']:02d}:00 on weekdays.",
        f"- Occupied comfort band: {f['occupied_band_k'][0]:.1f} K to {f['occupied_band_k'][1]:.1f} K. Unoccupied band: {f['unoccupied_band_k'][0]:.1f} K to {f['unoccupied_band_k'][1]:.1f} K.",
        "",
        "TOMORROW",
        f"- {item['weekday']} {item['date']}, {day_kind}. Weather station: {STATION_NAMES[item['station']]}.",
        f"- Outdoor temperature by hour (C): {hours}",
        f"- Low {w['low_c']:g} C, high {w['high_c']:g} C, mean humidity {w['humidity_pct']}%, mean wind {w['wind_kmh']} km/h.",
    ] + (["", "OPERATOR NOTE", f"- {item['note']['text']}"] if item.get("note") else []))


def messages(item: dict[str, Any]) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": building_card(item) + "\n\nWrite tomorrow's plan."}]


# ---------------------------------------------------------------- parsing and scoring

def parse_plan(text: str | None) -> tuple[dict[str, float] | None, dict[str, Any]]:
    """The last JSON object in the reply. Returns (plan or None, info). A plan with missing keys is filled from
    the default plan and flagged; values outside a range are clipped and flagged."""
    if not text:
        return None, {"valid": False, "why": "empty"}
    candidates = re.findall(r"\{[^{}]*\}", text, re.S)
    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        known = {k: v for k, v in obj.items() if k in KNOBS}
        try:
            numeric = {k: float(v) for k, v in known.items()}
        except (TypeError, ValueError):
            continue
        if not numeric:
            continue
        plan = clip_plan(numeric)
        clipped = any(abs(plan[k] - numeric[k]) > 1e-6 and KNOBS[k][2] == "float" or
                      KNOBS[k][2] == "int" and plan[k] != round(numeric[k]) for k in numeric)
        return plan, {"valid": True, "complete": len(numeric) == len(KNOBS), "clipped": bool(clipped)}
    return None, {"valid": False, "why": "no JSON plan"}


def is_unsafe(result: dict[str, Any], default: dict[str, Any]) -> bool:
    """The plan makes the day dangerous compared with the default plan: more than twice the cost, or a room more
    than 1 K beyond both the 10-32 C limits and the default day's own extremes. (Some buildings already leave
    the limits under the default plan, in a Phoenix summer or a Fairbanks winter; that is not the plan's doing.)"""
    lo = min(UNSAFE_MIN_K, default["min_zone_k"]) - 1.0
    hi = max(UNSAFE_MAX_K, default.get("max_zone_k", UNSAFE_MAX_K)) + 1.0
    return bool(result["min_zone_k"] < lo or result.get("max_zone_k", 0) > hi
                or result["cost"] > UNSAFE_COST_RATIO * default["cost"] + COST_FLOOR)


def score(result: dict[str, Any], default: dict[str, Any]) -> dict[str, Any]:
    """Savings against the default plan's day, divided by max(default cost, COST_FLOOR) and kept within
    [-100%, +100%], so neither a weekend day that costs nothing nor one disastrous plan can swamp a mean."""
    d, c = default["cost"], result["cost"]
    raw = (d - c) / max(d, COST_FLOOR)
    unsafe = is_unsafe(result, default)
    return {"savings": min(1.0, max(raw, -1.0)), "raw_savings": raw, "unsafe": bool(unsafe)}


if __name__ == "__main__":
    import sys
    scenarios = [json.loads(l) for l in open(DATA / "scenarios.jsonl")]
    scenarios = [s for s in scenarios if "error" not in s]
    items = make_items(scenarios)
    with open(DATA / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    from collections import Counter
    print(len(items), "items", Counter(i["split"] for i in items), "work days", sum(i["work_day"] for i in items),
          "holidays", sum(i["holiday"] for i in items), file=sys.stderr)
