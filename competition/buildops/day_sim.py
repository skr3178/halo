"""Run one building for one day under a plan in the official Smart Buildings simulator.

An item is a scenario (building x weather station) and a date. The simulator starts at noon the day before
and runs the default plan for 12 hours, so the plan starts from a realistic state instead of a building that
is at one temperature everywhere. Then the plan runs for 24 hours, from midnight, and only those 288 steps
are scored. Run from the starter kit's root: the scenario configs name their files relative to it.
"""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path
from typing import Any

import gin
import numpy as np

from sb_meta import create_building_meta_data
from smart_buildings.smart_control.environment import hybrid_action_environment

from plan_policy import PlanPolicy

WARMUP_STEPS = 144   # 12 hours of 5-minute steps under the default plan
DAY_STEPS = 288


def run_day(config_gin: str, date: str, plan: dict[str, Any] | None,
            overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score `plan` on `date` (YYYY-MM-DD). Returns the day's mean cost per step and its three parts.

    `overrides` sets gin macros for this day only, e.g. {"work_occupancy": 1, "latest_expected_departure_hour": 22}:
    this is how an operator note changes the day (fewer people, a late event, a new comfort band, prices).
    """
    t0 = time.time()
    start = dt.datetime.strptime(date, "%Y-%m-%d") - dt.timedelta(hours=12)
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config_file(config_gin)
        gin.parse_config(f"start_timestamp = '{start:%Y-%m-%d %H:%M}'")
        for name, value in (overrides or {}).items():
            gin.parse_config(f"{name} = {value!r}")
    env = hybrid_action_environment.HybridActionEnvironment()
    meta = create_building_meta_data(env, Path(config_gin).parent)

    responses: list[Any] = []
    compute = env.reward_function.compute_reward

    def recording_compute(info):
        response = compute(info)
        responses.append(response)
        return response

    env.reward_function.compute_reward = recording_compute

    policy = PlanPolicy(meta, env.action_spec())
    obs, _ = env.reset()
    for _ in range(WARMUP_STEPS):
        obs, _, _, _, _ = env.step(policy.get_action(obs))
    policy.set_plan(plan)
    responses.clear()
    rewards: list[float] = []
    zone_idx = meta["zone_temp_indices"]
    norm = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]
    min_zone_k, max_zone_k = 1e9, -1e9
    for _ in range(DAY_STEPS):
        obs, reward, _, _, _ = env.step(policy.get_action(obs))
        rewards.append(float(reward))
        zone_k = obs[zone_idx] * norm["sample_std"] + norm["sample_mean"]
        min_zone_k = min(min_zone_k, float(np.min(zone_k)))
        max_zone_k = max(max_zone_k, float(np.max(zone_k)))
    part = lambda name: float(np.mean([getattr(r, name) for r in responses[-DAY_STEPS:]]))
    return {
        "config": config_gin, "date": date, "plan": policy.plan, "overrides": overrides or {},
        "cost": -float(np.mean(rewards)),                       # the competition's metric for this day; lower is better
        "comfort": part("normalized_productivity_regret"),
        "energy": part("normalized_energy_cost"),
        "carbon": part("normalized_carbon_emission"),
        "min_zone_k": round(min_zone_k, 2),
        "max_zone_k": round(max_zone_k, 2),
        "seconds": round(time.time() - t0, 1),
    }
