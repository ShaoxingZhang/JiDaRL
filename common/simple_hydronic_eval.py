"""提供 simple_hydronic 策略 deterministic evaluation 和汇总指标计算。"""
from pathlib import Path

import numpy as np
import pandas as pd

import envs.simple_hydronic_env as hydronic
from utils.config_loader import load_config


_CONFIG = load_config()
_REPORTING = _CONFIG["reporting"]
EVAL_PROGRESS_INTERVAL = int(_REPORTING["eval_progress_interval"])


def evaluate_model(model, algo_name, out_detail_path):
    """用 deterministic policy 跑完整评估周期并保存明细数据。"""
    print(f"\n====================================================")
    print(f"Evaluating {algo_name}")
    print("====================================================")

    env = hydronic.SimpleHydronicTOUEnv(algo_name=f"{algo_name}_eval", training=False)
    obs, _ = env.reset()

    rows = []

    for rl_i in range(hydronic.N_RL_STEPS_PER_EPISODE):
        action, _ = model.predict(obs, deterministic=True)

        mapped = hydronic.map_action(action)
        control_payload = hydronic.build_control_payload(mapped)
        control_payload = hydronic.filter_payload_by_inputs(control_payload, env.inputs_meta)

        for sub_i in range(hydronic.ACTION_REPEAT):
            env.payload = hydronic.advance_case(env.testid, control_payload)
            st = hydronic.extract_state(env.payload)

            row = {
                "algo": algo_name,
                "rl_step": rl_i,
                "sub_step": sub_i,
                "boptest_step": rl_i * hydronic.ACTION_REPEAT + sub_i,

                "mechanical_cooling_on": mapped["mechanical_cooling_on"],
                "fan_ratio": mapped["fan_ratio"],
                "tzmax_c": mapped["tzmax_c"],
                "tprocoo_c": mapped["tprocoo_c"],

                "raw_action_0_mech": mapped["raw_action_0_mech"],
                "raw_action_1_fan": mapped["raw_action_1_fan"],
                "raw_action_2_tzmax": mapped["raw_action_2_tzmax"],
                "raw_action_3_tprocoo": mapped["raw_action_3_tprocoo"],
            }
            row.update(st)
            rows.append(row)

        obs = hydronic.make_observation(env.payload)

        if rl_i % EVAL_PROGRESS_INTERVAL == 0:
            last = rows[-1]
            print(
                f"{algo_name} eval | "
                f"rl_step={rl_i:04d}, "
                f"time={last['time_s']:.0f}, "
                f"hour={last['hour_of_day']:.1f}, "
                f"price={last['tou_price_$_per_kWh']:.5f}, "
                f"period={last['tou_period']}, "
                f"TN={last['TZon_North_C']:.2f}, "
                f"TS={last['TZon_South_C']:.2f}, "
                f"P={last['total_hvac_power_W']:.1f}, "
                f"cost={last['step_electricity_cost_$']:.4f}"
            )

    df = pd.DataFrame(rows)
    out_detail_path = Path(out_detail_path)
    out_detail_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_detail_path, index=False, encoding="utf-8-sig")

    summary = summarize_eval_detail(df, algo_name)

    print(f"\n{algo_name} evaluation summary:")
    print(pd.DataFrame([summary]).T)

    return df, summary


def summarize_eval_detail(df, algo_name):
    """从评估明细 DataFrame 汇总能耗、电费和舒适度指标。"""
    occ = df[df["occupied"] == 1]
    unocc = df[df["occupied"] == 0]
    super_peak = df[df["tou_period"] == "super_peak"]
    peak = df[df["tou_period"] == "peak"]
    off_peak = df[df["tou_period"] == "off_peak"]

    def s(frame, col):
        """计算某一列的求和，空数据时返回 0。"""
        return frame[col].sum() if len(frame) else 0.0

    def m(frame, col):
        """计算某一列的均值，空数据时返回 NaN。"""
        return frame[col].mean() if len(frame) else np.nan

    def mx(frame, col):
        """计算某一列的最大值，空数据时返回 NaN。"""
        return frame[col].max() if len(frame) else np.nan

    return {
        "algo": algo_name,
        "duration_days": hydronic.N_DAYS,
        "total_steps_15min": len(df),

        "tou_total_cost": s(df, "step_electricity_cost_$"),
        "total_energy_kWh": s(df, "energy_kWh"),
        "avg_effective_price": s(df, "step_electricity_cost_$") / s(df, "energy_kWh") if s(df, "energy_kWh") > 0 else np.nan,

        "off_peak_energy_kWh": s(off_peak, "energy_kWh"),
        "peak_energy_kWh": s(peak, "energy_kWh"),
        "super_peak_energy_kWh": s(super_peak, "energy_kWh"),

        "off_peak_cost": s(off_peak, "step_electricity_cost_$"),
        "peak_cost": s(peak, "step_electricity_cost_$"),
        "super_peak_cost": s(super_peak, "step_electricity_cost_$"),

        "total_comfort_violation_K2": s(df, "comfort_violation_K2"),
        "comfort_violation_hours": (df["comfort_violation_K2"] > 0).sum() * hydronic.BOPTEST_STEP / 3600.0,

        "occupied_comfort_violation_K2": s(occ, "comfort_violation_K2"),
        "occupied_violation_hours": (occ["comfort_violation_K2"] > 0).sum() * hydronic.BOPTEST_STEP / 3600.0 if len(occ) else 0.0,
        "occupied_mean_zone_temp_C": m(occ, "zone_temp_avg_C"),
        "occupied_max_zone_temp_C": mx(occ, "zone_temp_max_C"),

        "unoccupied_comfort_violation_K2": s(unocc, "comfort_violation_K2"),
        "unoccupied_violation_hours": (unocc["comfort_violation_K2"] > 0).sum() * hydronic.BOPTEST_STEP / 3600.0 if len(unocc) else 0.0,
        "unoccupied_mean_zone_temp_C": m(unocc, "zone_temp_avg_C"),
        "unoccupied_max_zone_temp_C": mx(unocc, "zone_temp_max_C"),

        "mean_mechanical_cooling_on": m(df, "mechanical_cooling_on"),
        "mean_fan_ratio": m(df, "fan_ratio"),
        "mean_tzmax_c": m(df, "tzmax_c"),
        "mean_tprocoo_c": m(df, "tprocoo_c"),

        "mean_total_power_W": m(df, "total_hvac_power_W"),
        "max_total_power_W": mx(df, "total_hvac_power_W"),
        "cooling_energy_kWh": s(df, "energy_kWh"),
    }
