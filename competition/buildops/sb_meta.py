"""Building metadata for a policy, without the starter kit's plotting imports.

Copied from smart_buildings/evaluate.py of the Smart Buildings competition starter kit (Apache-2.0, Copyright
2024-2026 The Smart Buildings Competition Authors; see the kit's LICENSE and NOTICE). evaluate.py imports
matplotlib for its charts, which Halo's images do not have; these functions do not need it. The imports below
register the simulator's gin configurables, exactly as evaluate.py does.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from smart_buildings.smart_control.reward import electricity_energy_cost  # noqa: F401
from smart_buildings.smart_control.reward import natural_gas_energy_cost  # noqa: F401
from smart_buildings.smart_control.reward import setpoint_energy_carbon_regret  # noqa: F401
from smart_buildings.smart_control.simulator import air_handler  # noqa: F401
from smart_buildings.smart_control.simulator import boiler  # noqa: F401
from smart_buildings.smart_control.simulator import building  # noqa: F401
from smart_buildings.smart_control.simulator import hot_water_system  # noqa: F401
from smart_buildings.smart_control.simulator import hvac_floorplan_based  # noqa: F401
from smart_buildings.smart_control.simulator import pump  # noqa: F401
from smart_buildings.smart_control.simulator import randomized_arrival_departure_occupancy  # noqa: F401
from smart_buildings.smart_control.simulator import setpoint_schedule  # noqa: F401
from smart_buildings.smart_control.simulator import simulator_building  # noqa: F401
from smart_buildings.smart_control.simulator import simulator_flexible_floor_plan  # noqa: F401
from smart_buildings.smart_control.simulator import stochastic_convection_simulator  # noqa: F401
from smart_buildings.smart_control.simulator import weather_controller  # noqa: F401
from smart_buildings.smart_control.utils import bounded_action_normalizer  # noqa: F401
from smart_buildings.smart_control.utils import environment_utils  # noqa: F401
from smart_buildings.smart_control.utils import observation_normalizer  # noqa: F401
from smart_buildings.smart_control.environment import hybrid_action_environment  # noqa: F401


# Setpoints that belong to one zone rather than to the plant. These are indexed
# by device rather than pooled into a list, because a zone policy needs the
# entry for one particular VAV and the plant lists are positional.
ZONE_ACTION_FIELDS = (
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
)


def get_action_indices(env) -> dict[str, Any]:
    """Return continuous-action indices grouped by the role of the setpoint.

    The plant roles are positional lists, in AHU order. The zone role is a
    mapping of device id to setpoint name to index, because a zone policy needs
    the entry for one particular VAV and has no order to count along.
    """
    temp_indices: list[int] = []
    pressure_indices: list[int] = []
    water_indices: list[int] = []
    recirculation_indices: list[int] = []
    zone_action_indices: dict[str, dict[str, int]] = {}

    continuous_idx = 0
    for device, action_name in env._device_action_tuples:
        if "run_command" in action_name:
            continue

        if "supply_air_temperature" in action_name:
            temp_indices.append(continuous_idx)
        elif "supply_water_temperature_setpoint" in action_name:
            water_indices.append(continuous_idx)
        elif action_name in ZONE_ACTION_FIELDS:
            zone_action_indices.setdefault(device, {})[action_name] = continuous_idx
        elif "recirculation" in action_name:
            recirculation_indices.append(continuous_idx)
        elif "pressure" in action_name:
            pressure_indices.append(continuous_idx)
        else:
            # Keep unknown continuous actions controllable as pressure-like values.
            pressure_indices.append(continuous_idx)

        continuous_idx += 1

    return {
        "temp_indices": temp_indices,
        "pressure_indices": pressure_indices,
        "water_indices": water_indices,
        "recirculation_indices": recirculation_indices,
        "zone_action_indices": zone_action_indices,
    }


def get_ahu_zone_assignments(
    env,
    rename_rooms_to_vavs: bool = False,
) -> dict[str, list[str]]:
    """Return AHU -> rooms/VAVs mapping.

    In the generated buildings, each room has one VAV, so room IDs and VAV IDs
    are equivalent for metadata purposes.

    If rename_rooms_to_vavs=False:
        {"ahu_1": ["room_1", "room_2", ...]}

    If rename_rooms_to_vavs=True:
        {"ahu_1": ["VAV_1", "VAV_2", ...]}
    """
    ahs = env.building.simulator._hvac.air_handler
    ahu_zone_assignments: dict[str, list[str]] = {}

    for ahu, rooms in ahs.ahu_zones_map.items():
        ahu_id = ahu.device_id()
        if rename_rooms_to_vavs:
            ahu_zone_assignments[ahu_id] = [
                room.replace("room_", "VAV_") for room in rooms
            ]
        else:
            ahu_zone_assignments[ahu_id] = list(rooms)

    return ahu_zone_assignments


def infer_num_floors(output_dir: Path) -> int:
    """Best-effort floor count from generated config.yaml, if available."""
    config_path = output_dir / "config.yaml"
    if not config_path.exists():
        return 1

    try:
        import yaml
    except ImportError:
        return 1

    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
        return int(cfg.get("floor_plan", {}).get("num_floors", 1))
    except (OSError, yaml.YAMLError, AttributeError, TypeError, ValueError) as e:
        # Best effort, but do not swallow a broken config silently: a scenario
        # that reports one floor when it has several renders wrong.
        print(f"warning: could not read num_floors from {config_path}: {e}")
        return 1


def get_observation_normalization_metadata(env):
    constants = env.observation_normalizer._normalization_constants
    metadata = {}
    for key, value in constants.items():
        metadata[key] = {
            "sample_mean": value.sample_mean,
            "sample_variance": value.sample_variance,
            "sample_std": float(np.sqrt(value.sample_variance)),
        }
    return metadata


def get_action_normalization_metadata(env):
    metadata = {}
    for name, n in env.action_normalizers.items():
        metadata[str(name)] = {
            "min_native_value": float(n.min_native_value),
            "max_native_value": float(n.max_native_value),
            "min_normalized_value": float(n.min_normalized_value),
            "max_normalized_value": float(n.max_normalized_value),
        }
    return metadata


def create_building_meta_data(env, output_dir: Path) -> dict[str, Any]:
    """Create participant-facing static metadata for one loaded environment."""
    action_spec = env.action_spec()
    n_discrete = int(action_spec["discrete_action"].shape[0])
    n_continuous = int(action_spec["continuous_action"].shape[0])

    action_indices = get_action_indices(env)

    field_names = list(env.field_names)
    zone_temp_indices = [
        i for i, name in enumerate(field_names) if "zone_air_temperature" in name
    ]

    floor_plan_path = output_dir / "floor_plan.npy"
    zone_map_path = output_dir / "zone_map.npy"
    floor_plan = np.load(floor_plan_path) if floor_plan_path.exists() else None
    zone_map = np.load(zone_map_path) if zone_map_path.exists() else None

    ahu_zone_assignments = get_ahu_zone_assignments(
        env,
        rename_rooms_to_vavs=False,
    )

    num_floors = infer_num_floors(output_dir)
    schedule = env.building.simulator._hvac.schedule

    observation_normalization_metadata = get_observation_normalization_metadata(env)
    action_normalization_metadata = get_action_normalization_metadata(env)

    # Keep both names: `ahu_zone_assignments` is the correct name; `aha_*` is
    # included because some scratch code used that typo.
    return {
        "n_discrete_action": n_discrete,
        "n_continuous_action": n_continuous,
        **action_indices,
        "zone_temp_indices": zone_temp_indices,
        "observation_field_names": field_names,
        "floor_plan": floor_plan,
        "zone_map": zone_map,
        "ahu_zone_assignments": ahu_zone_assignments,
        "num_floors": num_floors,
        "morning_start_hour": schedule.morning_start_hour,
        "evening_start_hour": schedule.evening_start_hour,
        "comfort_temp_window": schedule.comfort_temp_window,
        "eco_temp_window": schedule.eco_temp_window,
        "time_zone": schedule._time_zone,
        "holidays": schedule.holidays,
        "observation_normalization_metadata": observation_normalization_metadata,
        "action_normalization_metadata": action_normalization_metadata,
    }
