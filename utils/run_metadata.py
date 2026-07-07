from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import yaml

from utils.config_loader import PROJECT_ROOT


def _json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _reward_formula(mode):
    if mode == "legacy_tou_comfort":
        return {
            "expression": "reward = -step_cost - comfort_weight * comfort_violation",
            "terms": [
                "step_cost = energy_kWh * current_TOU_price",
                "comfort_weight can be overridden per training stage by comfort_weight_stage",
                "comfort_violation is calculated from occupied/unoccupied comfort bounds",
            ],
        }

    if mode == "tou_energy_occupied_comfort":
        return {
            "expression": "reward = -step_cost - energy_weight * energy_kWh - super_peak_energy_weight * energy_kWh during super_peak - occupied penalties - unoccupied comfort penalty",
            "terms": [
                "step_cost = energy_kWh * current_TOU_price",
                "energy_weight penalizes total HVAC energy every step",
                "super_peak_energy_weight adds an extra energy penalty during super_peak",
                "occupied_violation_flag_weight is subtracted when occupied comfort_violation > 0",
                "occupied_hot_discomfort_weight * hot_discomfort is subtracted when occupied",
                "occupied_max_temp_weight * max(0, zone_max_c - occupied_max_temp_threshold_c)^2 is subtracted when occupied",
                "unoccupied_comfort_weight * comfort_violation is subtracted when unoccupied",
            ],
        }

    if mode == "tou_asym_comfort_superpeak":
        return {
            "expression": "reward = -cost_norm - lambda_c * comfort_asym_norm - lambda_sp * is_super_peak * energy_norm",
            "terms": [
                "cost_norm = step_cost / cost_ref",
                "energy_norm = energy_kWh / energy_ref",
                "comfort_asym_norm = comfort_asym / comfort_ref",
                "occupied comfort_asym = 2.0 * hot_discomfort + 0.5 * cold_discomfort",
                "unoccupied comfort_asym = 0.2 * comfort_violation",
                "is_super_peak is true for the configured super_peak TOU period",
            ],
        }

    if mode == "tou_peak_cap_comfort_guard":
        return {
            "expression": "reward = -cost_norm - lambda_c * comfort_norm - occupied_violation_flag_weight * occupied_violation_flag - lambda_peak * is_super_peak * peak_excess_norm",
            "terms": [
                "cost_norm = step_cost / cost_ref",
                "comfort_norm = comfort_violation / comfort_ref",
                "occupied_violation_flag = 1 when occupied and comfort_violation > 0",
                "peak_excess = max(0, energy_kWh - superpeak_energy_cap_kWh)",
                "peak_excess_norm = peak_excess / energy_ref",
                "is_super_peak is true for the configured super_peak TOU period",
            ],
        }

    if mode == "tou_occupied_safety_margin_v2":
        return {
            "expression": "reward = -cost_norm - occupied_hot_margin_weight * occupied_hot_margin_norm - occupied_violation_flag_weight * occupied_violation_flag - occupied_cold_violation_weight * occupied_cold_violation_norm - unoccupied_comfort_weight * unoccupied_comfort_norm",
            "terms": [
                "cost_norm = step_cost / cost_ref",
                "occupied_hot_margin = sum(max(0, T_zone - (T_upper - margin))^2) when occupied",
                "occupied_cold_violation = sum(max(0, T_lower - T_zone)^2) when occupied",
                "occupied_violation_flag = 1 when occupied and comfort_violation > 0",
                "unoccupied_comfort = hot_discomfort + cold_discomfort when unoccupied",
                "all comfort terms are normalized by comfort_ref",
            ],
        }

    if mode == "tou_guarded_precooling_superpeak":
        return {
            "expression": "reward = -cost_norm - lambda_occ * occupied_comfort_norm - occupied_violation_flag_weight * occupied_violation_flag - lambda_pre * precool_high_temp_norm - lambda_sp * is_super_peak * energy_norm",
            "terms": [
                "cost_norm = step_cost / cost_ref",
                "occupied_comfort_norm = comfort_violation / comfort_ref when occupied",
                "occupied_violation_flag = 1 when occupied and comfort_violation > 0",
                "precool_high_temp = 1[11 <= hour < 14] * max(0, mean_zone_temp_C - T_pre_target)^2",
                "precool_high_temp_norm = precool_high_temp / comfort_ref",
                "energy_norm = energy_kWh / energy_ref during configured super_peak TOU period",
            ],
        }

    return {
        "expression": None,
        "terms": [f"Unsupported reward mode in current code: {mode}"],
    }


def _reward_metadata(config):
    reward = config.get("reward", {})
    mode = reward.get("mode", "tou_energy_occupied_comfort")
    return {
        "mode": mode,
        "config": reward,
        "formula": _reward_formula(mode),
    }


def _future_price_observation_entries(config):
    horizons = config.get("reward", {}).get("future_price_horizons_h", [])
    entries = []
    index = 10
    for horizon in horizons:
        entries.append({
            "index": index,
            "name": f"future_{horizon:g}h_mean_price_normalized",
            "expression": f"future_{horizon:g}h_mean_price / pricing.max_price",
        })
        index += 1
        entries.append({
            "index": index,
            "name": f"future_{horizon:g}h_max_price_normalized",
            "expression": f"future_{horizon:g}h_max_price / pricing.max_price",
        })
        index += 1
    return entries


def _observation_metadata(config):
    observation = config.get("observation", {})
    pricing = config.get("pricing", {})
    dimensions = [
        {"index": 0, "name": "north_zone_temperature_normalized", "expression": "(TZon_North_C - observation.zone_temp_center_c) / observation.zone_temp_scale_c"},
        {"index": 1, "name": "south_zone_temperature_normalized", "expression": "(TZon_South_C - observation.zone_temp_center_c) / observation.zone_temp_scale_c"},
        {"index": 2, "name": "outdoor_temperature_normalized", "expression": "(outdoor_temp_C - observation.outdoor_temp_center_c) / observation.outdoor_temp_scale_c"},
        {"index": 3, "name": "solar_global_normalized", "expression": "solar_global_W_m2 / observation.solar_scale"},
        {"index": 4, "name": "sin_hour_of_day", "expression": "sin(2*pi*hour/24)"},
        {"index": 5, "name": "cos_hour_of_day", "expression": "cos(2*pi*hour/24)"},
        {"index": 6, "name": "sin_day_of_week", "expression": "sin(2*pi*day_of_week/7)"},
        {"index": 7, "name": "cos_day_of_week", "expression": "cos(2*pi*day_of_week/7)"},
        {"index": 8, "name": "occupied", "expression": "1 if occupied else 0"},
        {"index": 9, "name": "current_price_normalized", "expression": "current_TOU_price / pricing.max_price"},
        *_future_price_observation_entries(config),
        {"index": 16, "name": "time_to_next_occupied_normalized", "expression": "min(time_to_next_occupied_h, observation.time_to_next_occupied_clip_h) / observation.time_to_next_occupied_clip_h"},
    ]
    return {
        "shape": observation.get("shape"),
        "dimensions": dimensions,
        "config": observation,
        "future_price_horizons_h": config.get("reward", {}).get("future_price_horizons_h"),
        "pricing_max_price": pricing.get("max_price"),
        "nan_inf_handling": {
            "nan_value": observation.get("nan_value"),
            "posinf_value": observation.get("posinf_value"),
            "neginf_value": observation.get("neginf_value"),
            "clip_low": observation.get("clip_low"),
            "clip_high": observation.get("clip_high"),
        },
    }


def _action_metadata(config):
    action = config.get("action_mapping", {})
    return {
        "shape": 4,
        "action_low": action.get("action_low"),
        "action_high": action.get("action_high"),
        "dimensions": [
            {
                "index": 0,
                "raw_name": "raw_action_0_mech",
                "mapped_name": "mechanical_cooling_on",
                "expression": "scale to [0, 1], then 1.0 if scaled value >= mechanical_threshold else 0.0",
            },
            {
                "index": 1,
                "raw_name": "raw_action_1_fan",
                "mapped_name": "fan_ratio",
                "expression": "scale to [0, 1], then set to 0.0 if below fan_deadband",
            },
            {
                "index": 2,
                "raw_name": "raw_action_2_tzmax",
                "mapped_name": "tzmax_c",
                "expression": "tzmax_min_c + scaled_value * (tzmax_max_c - tzmax_min_c)",
            },
            {
                "index": 3,
                "raw_name": "raw_action_3_tprocoo",
                "mapped_name": "tprocoo_c",
                "expression": "tprocoo_min_c + scaled_value * (tprocoo_max_c - tprocoo_min_c)",
            },
        ],
        "config": action,
        "boptest_inputs": config.get("boptest_keys", {}).get("inputs", {}),
    }


def _algorithm_metadata(config, algorithm_section):
    section = config.get(algorithm_section, {})
    keys = [
        "policy",
        "hyperparameters",
        "stages",
        "evaluation",
        "output",
        "legacy_reuse",
        "print_system_info",
    ]
    metadata = {key: section[key] for key in keys if key in section}

    if algorithm_section == "sac" and "training" in config:
        metadata["training"] = config["training"]

    return metadata


def _write_config_snapshot(config, config_path, snapshot_path):
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = Path(config_path)
    try:
        shutil.copyfile(config_path, snapshot_path)
    except OSError:
        with snapshot_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)


def write_run_metadata(
    run_dir,
    *,
    config,
    config_path,
    algorithm_name,
    algorithm_section,
    script_name,
    run_paths,
    extra_context=None,
):
    run_dir = Path(run_dir)
    metadata_dir = run_dir / "metadata"
    config_snapshot_path = metadata_dir / "config_snapshot.yaml"
    metadata_path = metadata_dir / "run_metadata.json"

    _write_config_snapshot(config, config_path, config_snapshot_path)

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": PROJECT_ROOT,
        "config_path": Path(config_path),
        "algorithm_name": algorithm_name,
        "algorithm_section": algorithm_section,
        "script_name": script_name,
        "run_dir": run_dir,
        "run_paths": run_paths,
        "episode": config.get("episode", {}),
        "boptest": config.get("boptest", {}),
        "pricing": config.get("pricing", {}),
        "reward": _reward_metadata(config),
        "reward_formula": _reward_metadata(config)["formula"],
        "observation": _observation_metadata(config),
        "action": _action_metadata(config),
        "algorithm": _algorithm_metadata(config, algorithm_section),
        "extra_context": extra_context or {},
        "metadata_files": {
            "config_snapshot": config_snapshot_path,
            "run_metadata": metadata_path,
        },
    }

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(metadata), f, ensure_ascii=False, indent=2)

    return {
        "config_snapshot": config_snapshot_path,
        "run_metadata": metadata_path,
    }
