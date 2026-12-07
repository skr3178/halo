"""A rule controller that runs one daily operating plan in the Smart Buildings simulator.

The control law is the starter kit's PIDPolicy (Apache-2.0, Smart Buildings Competition Authors, derived
from Google's sbsim): one PID loop per air handler on the mean temperature of its zones, fan pressure in
proportion to control effort, and a damper and reheat command per zone. This class adds the plan: when the
occupied band starts and ends, the occupied and unoccupied temperature targets, and four plant settings.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from smart_buildings.baselines.pid import PIDPolicy

from plan_space import DEFAULT_PLAN, KNOBS, clip_plan, random_plan  # noqa: F401


class PlanPolicy(PIDPolicy):
    """PIDPolicy driven by a plan. With no plan it behaves as the starter kit's PIDPolicy."""

    def __init__(self, building_meta_data, action_spec, plan: dict[str, Any] | None = None):
        super().__init__(building_meta_data, action_spec)
        self.set_plan(plan)

    @property
    def name(self) -> str:
        return "plan"

    def set_plan(self, plan: dict[str, Any] | None) -> None:
        self.plan = clip_plan(plan or {})
        self.kp = self.plan["gain"]

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        p = self.plan
        hour, day = self._get_hour_and_day(obs)
        start = self.morning_start_hour + p["occ_start_shift_h"]
        end = self.evening_start_hour + p["occ_end_shift_h"]
        if day < 5 and start <= hour < end:
            low = self.comfort_temp_window[0] + p["occ_heat_offset_k"]
            high = self.comfort_temp_window[1] + p["occ_cool_offset_k"]
        else:
            low = self.eco_temp_window[0] + p["night_heat_offset_k"]
            high = self.eco_temp_window[1] + p["night_cool_offset_k"]
        high = max(high, low + 0.5)

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        any_heating = False
        any_active = False

        for i, ctrl in enumerate(self.ahu_controllers):
            zone_obs_indices = ctrl["zone_obs_indices"]
            if not zone_obs_indices:
                continue
            avg_temp = float(np.mean([self._denormalize_zone_temp(v) for v in obs[zone_obs_indices]]))
            self._command_zones(continuous, ctrl["zones"], obs, low, high)
            error = self._deadband_error(avg_temp, low, high)
            state = self.pid_state[i]
            if error == 0.0:
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                continuous[ctrl["temp_idx"]] = -1.0
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = -1.0
                discrete[ctrl["run_discrete_idx"]] = 0
                continue
            state["integral"] = float(np.clip(state["integral"] + error, -self.integral_limit, self.integral_limit))
            derivative = error - state["prev_error"]
            state["prev_error"] = error
            u = float(np.clip(self.kp * error + self.ki * state["integral"] + self.kd * derivative, -1.0, 1.0))
            pressure = float(np.clip(2.0 * abs(u) - 1.0, -1.0, p["fan_cap"]))
            continuous[ctrl["temp_idx"]] = u
            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = pressure
            discrete[ctrl["run_discrete_idx"]] = 1
            any_active = True
            if error > 0:
                any_heating = True

        for i in self.recirculation_indices:
            continuous[i] = p["recirculation"]
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = p["hot_water_level"] if any_heating else -1.0
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = 1.0 if any_active else -1.0
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if any_active else 0
        return {"continuous_action": continuous, "discrete_action": discrete}
