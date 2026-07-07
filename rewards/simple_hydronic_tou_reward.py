"""定义 simple_hydronic TOU 实验的占用、舒适度和 reward 计算逻辑。"""
import numpy as np

from utils.config_loader import load_config
from utils.pricing import get_tou_price_from_time
from utils.time_utils import get_day_of_week, get_hour_of_day


_CONFIG = load_config()
_REWARD = _CONFIG["reward"]

OCC_LOWER_C, OCC_UPPER_C = [float(v) for v in _REWARD["occupied_bounds_c"]]
UNOCC_LOWER_C, UNOCC_UPPER_C = [float(v) for v in _REWARD["unoccupied_bounds_c"]]
OCCUPIED_DAYS = set(int(v) for v in _REWARD["occupied_days"])
OCCUPIED_START_HOUR = float(_REWARD["occupied_start_hour"])
OCCUPIED_END_HOUR = float(_REWARD["occupied_end_hour"])
FUTURE_PRICE_HORIZONS_H = [float(v) for v in _REWARD["future_price_horizons_h"]]
MAX_SEARCH_H = float(_REWARD["max_search_h"])
REWARD_MODE = _REWARD.get("mode", "tou_energy_occupied_comfort")
COMFORT_WEIGHT = float(_REWARD["comfort_weight"])
ENERGY_WEIGHT = float(_REWARD["energy_weight"])
SUPER_PEAK_ENERGY_WEIGHT = float(_REWARD["super_peak_energy_weight"])
OCCUPIED_VIOLATION_FLAG_WEIGHT = float(_REWARD["occupied_violation_flag_weight"])
OCCUPIED_HOT_DISCOMFORT_WEIGHT = float(_REWARD["occupied_hot_discomfort_weight"])
OCCUPIED_MAX_TEMP_WEIGHT = float(_REWARD["occupied_max_temp_weight"])
OCCUPIED_MAX_TEMP_THRESHOLD_C = float(_REWARD["occupied_max_temp_threshold_c"])
UNOCCUPIED_COMFORT_WEIGHT = float(_REWARD["unoccupied_comfort_weight"])
ASYM_LAMBDA_C = float(_REWARD.get("lambda_c", 2.0))
ASYM_LAMBDA_SP = float(_REWARD.get("lambda_sp", 0.5))
ASYM_COST_REF = float(_REWARD.get("cost_ref", 1.0))
ASYM_ENERGY_REF = float(_REWARD.get("energy_ref", 1.0))
ASYM_COMFORT_REF = float(_REWARD.get("comfort_ref", 1.0))
PEAK_CAP_LAMBDA_C = float(_REWARD.get("lambda_c", 6.0))
PEAK_CAP_LAMBDA_PEAK = float(_REWARD.get("lambda_peak", 1.2))
PEAK_CAP_SUPERPEAK_ENERGY_CAP_KWH = float(_REWARD.get("superpeak_energy_cap_kwh", 2.2))
SAFETY_MARGIN_C = float(_REWARD.get("margin", 0.5))
SAFETY_OCCUPIED_HOT_MARGIN_WEIGHT = float(_REWARD.get("occupied_hot_margin_weight", 5.0))
SAFETY_OCCUPIED_COLD_VIOLATION_WEIGHT = float(_REWARD.get("occupied_cold_violation_weight", 0.5))
PRECOOL_LAMBDA_OCC = float(_REWARD.get("lambda_occ", 6.0))
PRECOOL_LAMBDA_PRE = float(_REWARD.get("lambda_pre", 0.8))
PRECOOL_LAMBDA_SP = float(_REWARD.get("lambda_sp", 0.25))
PRECOOL_T_PRE_TARGET_C = float(_REWARD.get("T_pre_target", 24.2))
ASYM_EPS = 1e-8


def is_occupied(time_s):
    """根据星期和小时判断当前是否为有人时段。"""
    hour = get_hour_of_day(time_s)
    dow = get_day_of_week(time_s)
    return bool(dow in OCCUPIED_DAYS and OCCUPIED_START_HOUR <= hour < OCCUPIED_END_HOUR)


def get_comfort_bounds(time_s):
    """根据当前是否有人返回对应的舒适温度上下界。"""
    if is_occupied(time_s):
        return OCC_LOWER_C, OCC_UPPER_C
    return UNOCC_LOWER_C, UNOCC_UPPER_C


def calc_comfort_violation(zone_values, lower_c, upper_c):
    """计算区域温度超过舒适范围产生的冷热违规量。"""
    hot_discomfort = sum(max(0.0, t - upper_c) ** 2 for t in zone_values if not np.isnan(t))
    cold_discomfort = sum(max(0.0, lower_c - t) ** 2 for t in zone_values if not np.isnan(t))
    comfort_violation = hot_discomfort + cold_discomfort
    return hot_discomfort, cold_discomfort, comfort_violation


def future_price_features(time_s, boptest_step):
    """计算未来多个时间窗口内的平均和最高 TOU 电价特征。"""
    out = []

    for h in FUTURE_PRICE_HORIZONS_H:
        prices = []
        n = int(h * 3600.0 / boptest_step)
        for i in range(1, n + 1):
            t = time_s + i * boptest_step
            _, p = get_tou_price_from_time(t)
            prices.append(p)

        out.append(float(np.mean(prices)))
        out.append(float(np.max(prices)))

    return out


def time_to_next_occupied_h(time_s, boptest_step, max_search_h=MAX_SEARCH_H):
    """计算距离下一次有人时段开始还有多少小时。"""
    if is_occupied(time_s):
        return 0.0

    n = int(max_search_h * 3600.0 / boptest_step)
    for i in range(1, n + 1):
        t = time_s + i * boptest_step
        if is_occupied(t):
            return i * boptest_step / 3600.0

    return float(max_search_h)


def calculate_step_reward(
    step_cost,
    energy_kwh,
    tou_period,
    occupied,
    hot_discomfort,
    comfort_violation,
    zone_max_c,
    reward_mode=REWARD_MODE,
    comfort_weight=COMFORT_WEIGHT,
    cold_discomfort=None,
    zone_temperatures_c=None,
    current_hour_h=None,
):
    """根据配置选择的 reward 公式计算单步 reward。"""
    if reward_mode == "legacy_tou_comfort":
        return -step_cost - float(comfort_weight) * comfort_violation

    if reward_mode == "tou_asym_comfort_superpeak":
        cold_discomfort = max(0.0, comfort_violation - hot_discomfort)
        if occupied:
            comfort_asym = 2.0 * hot_discomfort + 0.5 * cold_discomfort
        else:
            comfort_asym = 0.2 * comfort_violation

        cost_norm = step_cost / max(ASYM_COST_REF, ASYM_EPS)
        energy_norm = energy_kwh / max(ASYM_ENERGY_REF, ASYM_EPS)
        comfort_asym_norm = comfort_asym / max(ASYM_COMFORT_REF, ASYM_EPS)
        is_super_peak = 1.0 if tou_period == "super_peak" else 0.0
        return -cost_norm - ASYM_LAMBDA_C * comfort_asym_norm - ASYM_LAMBDA_SP * is_super_peak * energy_norm

    if reward_mode == "tou_peak_cap_comfort_guard":
        cost_norm = step_cost / max(ASYM_COST_REF, ASYM_EPS)
        comfort_norm = comfort_violation / max(ASYM_COMFORT_REF, ASYM_EPS)
        occupied_violation_flag = 1.0 if occupied and comfort_violation > 0.0 else 0.0
        is_super_peak = 1.0 if tou_period == "super_peak" else 0.0
        peak_excess = max(0.0, energy_kwh - PEAK_CAP_SUPERPEAK_ENERGY_CAP_KWH)
        peak_excess_norm = peak_excess / max(ASYM_ENERGY_REF, ASYM_EPS)
        return (
            -cost_norm
            - PEAK_CAP_LAMBDA_C * comfort_norm
            - OCCUPIED_VIOLATION_FLAG_WEIGHT * occupied_violation_flag
            - PEAK_CAP_LAMBDA_PEAK * is_super_peak * peak_excess_norm
        )

    if reward_mode == "tou_occupied_safety_margin_v2":
        cost_norm = step_cost / max(ASYM_COST_REF, ASYM_EPS)
        cold_violation = max(0.0, comfort_violation - hot_discomfort) if cold_discomfort is None else cold_discomfort
        if occupied:
            temperatures = [] if zone_temperatures_c is None else zone_temperatures_c
            occupied_hot_margin = sum(
                max(0.0, t - (OCC_UPPER_C - SAFETY_MARGIN_C)) ** 2
                for t in temperatures
                if not np.isnan(t)
            )
            occupied_cold_violation = cold_violation
            occupied_violation_flag = 1.0 if comfort_violation > 0.0 else 0.0
            unoccupied_comfort = 0.0
        else:
            occupied_hot_margin = 0.0
            occupied_cold_violation = 0.0
            occupied_violation_flag = 0.0
            unoccupied_comfort = comfort_violation

        occupied_hot_margin_norm = occupied_hot_margin / max(ASYM_COMFORT_REF, ASYM_EPS)
        occupied_cold_violation_norm = occupied_cold_violation / max(ASYM_COMFORT_REF, ASYM_EPS)
        unoccupied_comfort_norm = unoccupied_comfort / max(ASYM_COMFORT_REF, ASYM_EPS)
        return (
            -cost_norm
            - SAFETY_OCCUPIED_HOT_MARGIN_WEIGHT * occupied_hot_margin_norm
            - OCCUPIED_VIOLATION_FLAG_WEIGHT * occupied_violation_flag
            - SAFETY_OCCUPIED_COLD_VIOLATION_WEIGHT * occupied_cold_violation_norm
            - UNOCCUPIED_COMFORT_WEIGHT * unoccupied_comfort_norm
        )

    if reward_mode == "tou_guarded_precooling_superpeak":
        temperatures = [] if zone_temperatures_c is None else zone_temperatures_c
        valid_temperatures = [t for t in temperatures if not np.isnan(t)]
        mean_zone_temp_c = float(np.mean(valid_temperatures)) if valid_temperatures else zone_max_c
        hour = -1.0 if current_hour_h is None else float(current_hour_h)

        cost_norm = step_cost / max(ASYM_COST_REF, ASYM_EPS)
        occupied_comfort = comfort_violation if occupied else 0.0
        occupied_comfort_norm = occupied_comfort / max(ASYM_COMFORT_REF, ASYM_EPS)
        occupied_violation_flag = 1.0 if occupied and comfort_violation > 0.0 else 0.0
        is_pre_peak = 1.0 if 11.0 <= hour < 14.0 else 0.0
        precool_high_temp = is_pre_peak * max(0.0, mean_zone_temp_c - PRECOOL_T_PRE_TARGET_C) ** 2
        precool_high_temp_norm = precool_high_temp / max(ASYM_COMFORT_REF, ASYM_EPS)
        is_super_peak = 1.0 if tou_period == "super_peak" else 0.0
        energy_norm = energy_kwh / max(ASYM_ENERGY_REF, ASYM_EPS)
        return (
            -cost_norm
            - PRECOOL_LAMBDA_OCC * occupied_comfort_norm
            - OCCUPIED_VIOLATION_FLAG_WEIGHT * occupied_violation_flag
            - PRECOOL_LAMBDA_PRE * precool_high_temp_norm
            - PRECOOL_LAMBDA_SP * is_super_peak * energy_norm
        )

    if reward_mode != "tou_energy_occupied_comfort":
        raise ValueError(f"Unsupported reward mode: {reward_mode}")

    reward = -step_cost - ENERGY_WEIGHT * energy_kwh

    if tou_period == "super_peak":
        reward -= SUPER_PEAK_ENERGY_WEIGHT * energy_kwh

    if occupied:
        if comfort_violation > 0.0:
            reward -= OCCUPIED_VIOLATION_FLAG_WEIGHT
        reward -= OCCUPIED_HOT_DISCOMFORT_WEIGHT * hot_discomfort
        reward -= OCCUPIED_MAX_TEMP_WEIGHT * max(0.0, zone_max_c - OCCUPIED_MAX_TEMP_THRESHOLD_C) ** 2
    else:
        reward -= UNOCCUPIED_COMFORT_WEIGHT * comfort_violation

    return reward
