"""Operator notes: plain-language notes that change what the right plan is.

Each note comes with the simulator overrides that make it true for that day: fewer people (work_occupancy), a
closed building (no occupants), prices or a carbon alert (the cost weights), or comfort first (the comfort
weight). The default plan does not read notes, so a planner that ignores them is scored against a day that has
changed under it. Notes that would only move the building's schedule or comfort band are left out on purpose:
the plan's settings are offsets from the schedule, so the default plan follows such a change by itself.

    python3 buildops/notes.py   # appends note variants to scratch/buildops_data/items.jsonl (idempotent)

A note item is a copy of a plain item with "note" and "overrides", and id "<plain id>+<note type>".
Train items and evaluation items get notes from separate template sets' seeds, but share the templates; the
held-out phrasings in HELD_OUT_TEMPLATES are used only for test and fresh items.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

DATA = Path("/media/skr/storage/kaggle/halo/scratch/buildops_data")
SHARE = {"train": 0.5, "dev": 0.5, "test": 0.5, "fresh": 0.5}  # share of plain items that get a note variant

# type: (needs a working day, needs >= 2 occupants per room, templates)
TEMPLATES = {
    "fewer_people": (True, True, [
        "About half of the staff are working from home tomorrow, so expect roughly {n} person per room instead of {usual}.",
        "Tomorrow is a remote-work day for most teams: only about {n} occupant per room is expected (normally {usual}).",
        "HR says attendance will be low tomorrow, around {n} person per room rather than the usual {usual}.",
    ]),
    "closed": (True, False, [
        "The building is closed tomorrow for an off-site training day. Nobody will come in.",
        "Tomorrow the office is shut (staff are at the annual off-site). Expect no occupants all day.",
        "Facilities notice: no one will be in the building tomorrow; all staff are working elsewhere.",
    ]),
    "price_spike": (False, False, [
        "Electricity and gas prices are expected to be three times higher than normal tomorrow.",
        "The utility has warned of a price spike tomorrow: energy will cost about 3x the usual rate.",
        "Tomorrow is a peak-pricing day. Every kWh of energy costs roughly triple.",
    ]),
    "carbon_alert": (False, False, [
        "The grid operator has issued a high-carbon alert for tomorrow; our carbon target counts three times as much.",
        "Tomorrow the grid runs mostly on fossil plants. Management wants carbon weighted three times higher than usual.",
        "Carbon alert for tomorrow: emissions count triple in our reporting.",
    ]),
    "comfort_first": (True, False, [
        "Important client visit tomorrow: occupant comfort matters much more than energy cost.",
        "Tomorrow is the board meeting and the CEO is in. Keep people comfortable; energy cost is secondary.",
        "Comfort complaints have reached the director. Tomorrow, prioritise occupant comfort over energy savings.",
    ]),
}
HELD_OUT_TEMPLATES = {
    "fewer_people": "Most of the team is travelling tomorrow; plan for about {n} person per room (usually {usual}).",
    "closed": "Tomorrow is a company-wide day off for this site. The building will be empty.",
    "price_spike": "Energy tariffs triple tomorrow because of a supply shortage.",
    "carbon_alert": "Tomorrow's grid electricity will be very carbon-intensive; weight carbon three times as heavily.",
    "comfort_first": "A delegation of investors tours the building tomorrow. Comfort is the priority, not energy.",
}
BASE_WEIGHTS = {"productivity_weight": 0.6, "energy_cost_weight": 0.2, "carbon_emission_weight": 0.2}


def overrides_for(kind: str, item: dict) -> dict:
    occ = item["facts"]["occupants_per_room"]
    if kind == "fewer_people":
        return {"work_occupancy": max(1, occ // 2)}
    if kind == "closed":
        return {"work_occupancy": 0}
    if kind == "price_spike":
        return {"energy_cost_weight": 0.6}
    if kind == "carbon_alert":
        return {"carbon_emission_weight": 0.6}
    if kind == "comfort_first":
        return {"productivity_weight": 1.2}
    raise ValueError(kind)


def make_note(item: dict, rng: random.Random) -> dict | None:
    kinds = [k for k, (work, multi, _) in TEMPLATES.items()
             if (item["work_day"] or not work) and (item["facts"]["occupants_per_room"] >= 2 or not multi)]
    if not kinds:
        return None
    kind = rng.choice(kinds)
    occ = item["facts"]["occupants_per_room"]
    held_out = item["split"] not in ("train", "dev") and rng.random() < 0.5
    template = HELD_OUT_TEMPLATES[kind] if held_out else rng.choice(TEMPLATES[kind][2])
    text = template.format(n=max(1, occ // 2), usual=occ)
    return {**item, "id": f"{item['id']}+{kind}", "base_id": item["id"],
            "note": {"type": kind, "text": text, "held_out_phrasing": held_out},
            "overrides": overrides_for(kind, item)}


def main() -> None:
    path = DATA / "items.jsonl"
    items = [json.loads(l) for l in open(path)]
    have = {it["id"] for it in items}
    plain = [it for it in items if "note" not in it]
    new = []
    for it in plain:
        rng = random.Random("note:" + it["id"])
        if rng.random() >= SHARE[it["split"]]:
            continue
        n = make_note(it, rng)
        if n and n["id"] not in have:
            new.append(n)
    with open(path, "a") as f:
        for n in new:
            f.write(json.dumps(n) + "\n")
    from collections import Counter
    print(f"added {len(new)} note items:", Counter(n["split"] for n in new), Counter(n["note"]["type"] for n in new))


if __name__ == "__main__":
    main()
