"""The daily plan: its knobs, their ranges, the default plan. Plain Python, no simulator imports."""
from __future__ import annotations

import random
from typing import Any

# knob: (low, high, kind). Temperature targets are offsets in kelvin from the building's own schedule,
# so one plan format fits every building.
KNOBS: dict[str, tuple[float, float, str]] = {
    "occ_start_shift_h": (-4, 3, "int"),      # hours added to the scheduled morning start (negative = earlier)
    "occ_end_shift_h": (-4, 2, "int"),        # hours added to the scheduled evening start
    "occ_heat_offset_k": (-1.0, 2.0, "float"),    # occupied heating target = comfort low + offset
    "occ_cool_offset_k": (-2.0, 1.0, "float"),    # occupied cooling target = comfort high + offset
    "night_heat_offset_k": (-6.0, 3.0, "float"),  # unoccupied heating target = eco low + offset
    "night_cool_offset_k": (-1.0, 7.0, "float"),  # unoccupied cooling target = eco high + offset
    "hot_water_level": (-1.0, 1.0, "float"),      # supply-water temperature command while heating
    "recirculation": (-1.0, 1.0, "float"),        # recirculation command (1 = as much return air as allowed)
    "fan_cap": (-0.5, 1.0, "float"),              # upper limit of the static-pressure command
    "gain": (0.2, 1.5, "float"),                  # proportional gain of the air-handler loop
}
DEFAULT_PLAN: dict[str, float] = {
    "occ_start_shift_h": 0, "occ_end_shift_h": 0, "occ_heat_offset_k": 0.0, "occ_cool_offset_k": 0.0,
    "night_heat_offset_k": 0.0, "night_cool_offset_k": 0.0, "hot_water_level": 1.0, "recirculation": 1.0,
    "fan_cap": 1.0, "gain": 0.5,
}


def clip_plan(plan: dict[str, Any]) -> dict[str, float]:
    """Fill missing knobs with the default and clip every knob to its range."""
    out: dict[str, float] = {}
    for name, (low, high, kind) in KNOBS.items():
        value = float(plan.get(name, DEFAULT_PLAN[name]))
        value = min(high, max(low, value))
        out[name] = int(round(value)) if kind == "int" else round(value, 2)
    return out


def random_plan(rng: random.Random) -> dict[str, float]:
    plan = {}
    for name, (low, high, kind) in KNOBS.items():
        plan[name] = rng.randint(int(low), int(high)) if kind == "int" else rng.uniform(low, high)
    return clip_plan(plan)
