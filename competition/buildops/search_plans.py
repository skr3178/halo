"""Plan candidates for the teacher search. Standard library and plan_space only (Modal's CLI environment has no
numpy), so modal_search.py, the teacher summary and the data scripts all rebuild exactly the same candidates."""
from __future__ import annotations

import json
import random

ROUND1_RANDOM = 13
ROUND2 = 16



def plan_key(plan: dict) -> str:
    return json.dumps(plan, sort_keys=True)


def rule_plans(item: dict) -> list[dict]:
    """Line occupied mode up with the occupants: start an hour before the earliest arrival, end at the latest
    departure. The second also deepens the night setback."""
    from plan_space import DEFAULT_PLAN, clip_plan
    f = item["facts"]
    aligned = dict(DEFAULT_PLAN, occ_start_shift_h=(f["arrive_h"][0] - 1) - f["occupied_from_h"],
                   occ_end_shift_h=f["leave_h"][1] - f["occupied_to_h"])
    eco = dict(aligned, night_heat_offset_k=-3.0, night_cool_offset_k=3.0)
    return [clip_plan(aligned), clip_plan(eco)]


def round1_plans(item: dict) -> list[dict]:
    from plan_space import DEFAULT_PLAN, clip_plan, random_plan
    rng = random.Random("r1:" + item["id"])
    return [clip_plan(DEFAULT_PLAN)] + rule_plans(item) + [random_plan(rng) for _ in range(ROUND1_RANDOM)]


def round2_plans(item: dict, done: list[dict]) -> list[dict]:
    from plan_space import KNOBS, clip_plan
    rng = random.Random("r2:" + item["id"])
    best = sorted((r for r in done if "cost" in r), key=lambda r: r["cost"])[:3]
    seen = {plan_key(r["plan"]) for r in done}
    out = []
    for i in range(ROUND2 * 5):
        if len(out) == ROUND2 or not best:
            break
        parent = best[i % len(best)]["plan"]
        child = {}
        for k, (lo, hi, kind) in KNOBS.items():
            v = parent[k] + rng.gauss(0, 0.15 * (hi - lo))
            child[k] = round(v) if kind == "int" else v
        child = clip_plan(child)
        if plan_key(child) not in seen:
            seen.add(plan_key(child))
            out.append(child)
    return out
