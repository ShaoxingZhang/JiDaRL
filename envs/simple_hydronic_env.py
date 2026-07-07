"""实现 simple_hydronic TOU 控制实验的 Gymnasium 环境、状态提取和动作映射。是真正的 RL Gym 环境"""
import numpy as np

import gymnasium as gym
from gymnasium import spaces

from envs import simple_hydronic_boptest as boptest
from rewards.simple_hydronic_tou_reward import (
    COMFORT_WEIGHT,
    REWARD_MODE,
    calc_comfort_violation,
    calculate_step_reward,
    future_price_features,
    get_comfort_bounds,
    is_occupied,
    time_to_next_occupied_h,
)
from utils.config_loader import load_config
from utils.payload_utils import add_override, add_temp_override, get_power_sum, safe_get
from utils.pricing import MAX_TOU_PRICE, get_tou_price_from_time
from utils.time_utils import get_day_of_week, get_hour_of_day
from utils.unit_conversion import k_to_c


_CONFIG = load_config()
_BOPTEST = _CONFIG["boptest"]
_EPISODE = _CONFIG["episode"]
_REWARD = _CONFIG["reward"]
_KEYS = _CONFIG["boptest_keys"]
_INPUTS = _KEYS["inputs"]
_ACTION = _CONFIG["action_mapping"]
_OBS = _CONFIG["observation"]

API_URL = _BOPTEST["api_url"]
TESTCASE_NAME = _BOPTEST["testcase_name"]

START_TIME_S = int(_EPISODE["start_time_s"])
END_TIME_S = int(_EPISODE["end_time_s"])
WARMUP_PERIOD_S = int(_EPISODE["warmup_period_s"])

BOPTEST_STEP = int(_EPISODE["boptest_step"])
ACTION_REPEAT = int(_EPISODE["action_repeat"])
N_DAYS = int((END_TIME_S - START_TIME_S) / 86400)
N_BOPTEST_STEPS = int((END_TIME_S - START_TIME_S) / BOPTEST_STEP)
N_RL_STEPS_PER_EPISODE = N_BOPTEST_STEPS // ACTION_REPEAT

N_TRAIN_EPISODES = int(_EPISODE["n_train_episodes"])
TOTAL_TRAIN_TIMESTEPS = N_TRAIN_EPISODES * N_RL_STEPS_PER_EPISODE

COMFORT_WEIGHT = float(_REWARD["comfort_weight"])
SEED = int(_EPISODE["seed"])

ZONE_NZ_KEY = _KEYS["zone_nz_key"]
ZONE_SZ_KEY = _KEYS["zone_sz_key"]
WEATHER_TEMP_KEY = _KEYS["weather_temp_key"]
SOLAR_KEY = _KEYS["solar_key"]

COOLING_POWER_KEYS = list(_KEYS["cooling_power_keys"])
HEATING_POWER_KEYS = list(_KEYS["heating_power_keys"])
FAN_POWER_KEYS = list(_KEYS["fan_power_keys"])
ALL_POWER_KEYS = COOLING_POWER_KEYS + HEATING_POWER_KEYS + FAN_POWER_KEYS

TZMAX_NZ = _INPUTS["tzmax_nz"]
TZMAX_SZ = _INPUTS["tzmax_sz"]
TZMIN_NZ = _INPUTS["tzmin_nz"]
TZMIN_SZ = _INPUTS["tzmin_sz"]

TPRO_COO = _INPUTS["tpro_coo"]
TPRO_HEA = _INPUTS["tpro_hea"]

TSUP_AHU_COO_NZ = _INPUTS["tsup_ahu_coo_nz"]
TSUP_AHU_COO_SZ = _INPUTS["tsup_ahu_coo_sz"]
TSUP_EMI_COO_NZ = _INPUTS["tsup_emi_coo_nz"]
TSUP_EMI_COO_SZ = _INPUTS["tsup_emi_coo_sz"]

TSUP_AHU_HEA_NZ = _INPUTS["tsup_ahu_hea_nz"]
TSUP_AHU_HEA_SZ = _INPUTS["tsup_ahu_hea_sz"]
TSUP_EMI_HEA_NZ = _INPUTS["tsup_emi_hea_nz"]
TSUP_EMI_HEA_SZ = _INPUTS["tsup_emi_hea_sz"]

TSUP_AHU_NZ = _INPUTS["tsup_ahu_nz"]
TSUP_AHU_SZ = _INPUTS["tsup_ahu_sz"]

BYPASS_NZ = _INPUTS["bypass_nz"]
BYPASS_SZ = _INPUTS["bypass_sz"]

AHU_FAN_KEYS = list(_KEYS["ahu_fan_keys"])
COOLING_OPERATION_KEYS = list(_KEYS["cooling_operation_keys"])
HEATING_OFF_KEYS = list(_KEYS["heating_off_keys"])

ACTION_LOW = float(_ACTION["action_low"])
ACTION_HIGH = float(_ACTION["action_high"])
MECHANICAL_THRESHOLD = float(_ACTION["mechanical_threshold"])
FAN_DEADBAND = float(_ACTION["fan_deadband"])
TZMAX_MIN_C = float(_ACTION["tzmax_min_c"])
TZMAX_MAX_C = float(_ACTION["tzmax_max_c"])
TPROCOO_MIN_C = float(_ACTION["tprocoo_min_c"])
TPROCOO_MAX_C = float(_ACTION["tprocoo_max_c"])
HEATING_RELAX_NZ_C = float(_ACTION["heating_relax_nz_c"])
HEATING_RELAX_SZ_C = float(_ACTION["heating_relax_sz_c"])
HEATING_OFF_SETPOINT_C = float(_ACTION["heating_off_setpoint_c"])
AHU_SUPPLY_MECH_COOLING_C = float(_ACTION["ahu_supply_mech_cooling_c"])
AHU_SUPPLY_FREE_COOLING_C = float(_ACTION["ahu_supply_free_cooling_c"])

ZONE_TEMP_CENTER_C = float(_OBS["zone_temp_center_c"])
ZONE_TEMP_SCALE_C = float(_OBS["zone_temp_scale_c"])
OUTDOOR_TEMP_CENTER_C = float(_OBS["outdoor_temp_center_c"])
OUTDOOR_TEMP_SCALE_C = float(_OBS["outdoor_temp_scale_c"])
SOLAR_SCALE = float(_OBS["solar_scale"])
TIME_TO_NEXT_OCCUPIED_CLIP_H = float(_OBS["time_to_next_occupied_clip_h"])
OBS_NAN_VALUE = float(_OBS["nan_value"])
OBS_POSINF_VALUE = float(_OBS["posinf_value"])
OBS_NEGINF_VALUE = float(_OBS["neginf_value"])
OBS_CLIP_LOW = float(_OBS["clip_low"])
OBS_CLIP_HIGH = float(_OBS["clip_high"])
OBS_SHAPE = int(_OBS["shape"])


def unwrap_payload(resp_json):
    """从 BOPTEST 响应中取出 payload 或 result 内容。"""
    return boptest.unwrap_payload(resp_json)


def request_json(method, path, json_body=None, timeout=None):
    """发送 BOPTEST HTTP 请求并返回 JSON 结果。"""
    return boptest.request_json(API_URL, method, path, json_body=json_body, timeout=timeout)


def wait_api_ready(timeout_s=None):
    """轮询 BOPTEST API，直到服务 ready 或超时。"""
    return boptest.wait_api_ready(API_URL, timeout_s=timeout_s)


def select_testcase(max_retries=None):
    """调用 BOPTEST API 选择 testcase 并返回 testid。"""
    return boptest.select_testcase(API_URL, TESTCASE_NAME, max_retries=max_retries)


def set_step(testid):
    """设置 BOPTEST 仿真步长。"""
    return boptest.set_step(API_URL, testid, BOPTEST_STEP)


def initialize_case(testid):
    """初始化 BOPTEST testcase 到指定起始时间。"""
    return boptest.initialize_case(API_URL, testid, START_TIME_S, WARMUP_PERIOD_S)


def advance_case(testid, control_payload):
    """用控制 payload 推进一步 BOPTEST 仿真。"""
    return boptest.advance_case(API_URL, testid, control_payload)


def get_inputs_metadata(testid):
    """读取 testcase 支持的输入变量元数据。"""
    return boptest.get_inputs_metadata(API_URL, testid)


filter_payload_by_inputs = boptest.filter_payload_by_inputs


def _scale_unit_interval(value):
    """把 action 值从配置的动作范围线性映射到 0 到 1。"""
    return (value - ACTION_LOW) / (ACTION_HIGH - ACTION_LOW)


def map_action(action):
    """把 SAC 连续 action 映射成可解释的控制量。"""
    a = np.clip(np.array(action, dtype=float), ACTION_LOW, ACTION_HIGH)

    mech_raw = _scale_unit_interval(a[0])
    fan_ratio = _scale_unit_interval(a[1])
    tzmax_c = TZMAX_MIN_C + _scale_unit_interval(a[2]) * (TZMAX_MAX_C - TZMAX_MIN_C)
    tprocoo_c = TPROCOO_MIN_C + _scale_unit_interval(a[3]) * (TPROCOO_MAX_C - TPROCOO_MIN_C)

    mechanical_cooling_on = 1.0 if mech_raw >= MECHANICAL_THRESHOLD else 0.0

    if fan_ratio < FAN_DEADBAND:
        fan_ratio = 0.0

    return {
        "mechanical_cooling_on": mechanical_cooling_on,
        "fan_ratio": float(fan_ratio),
        "tzmax_c": float(tzmax_c),
        "tprocoo_c": float(tprocoo_c),
        "raw_action_0_mech": float(a[0]),
        "raw_action_1_fan": float(a[1]),
        "raw_action_2_tzmax": float(a[2]),
        "raw_action_3_tprocoo": float(a[3]),
    }


def build_control_payload(mapped_action):
    """根据映射后的控制量构造 BOPTEST override payload。"""
    payload = {}

    mech = mapped_action["mechanical_cooling_on"]
    fan = mapped_action["fan_ratio"]
    tzmax = mapped_action["tzmax_c"]
    tcoo = mapped_action["tprocoo_c"]

    add_temp_override(payload, TZMAX_NZ, tzmax)
    add_temp_override(payload, TZMAX_SZ, tzmax)

    add_temp_override(payload, TZMIN_NZ, HEATING_RELAX_NZ_C)
    add_temp_override(payload, TZMIN_SZ, HEATING_RELAX_SZ_C)

    add_temp_override(payload, TPRO_COO, tcoo)
    add_temp_override(payload, TSUP_AHU_COO_NZ, tcoo)
    add_temp_override(payload, TSUP_AHU_COO_SZ, tcoo)
    add_temp_override(payload, TSUP_EMI_COO_NZ, tcoo)
    add_temp_override(payload, TSUP_EMI_COO_SZ, tcoo)

    add_temp_override(payload, TPRO_HEA, HEATING_OFF_SETPOINT_C)
    add_temp_override(payload, TSUP_AHU_HEA_NZ, HEATING_OFF_SETPOINT_C)
    add_temp_override(payload, TSUP_AHU_HEA_SZ, HEATING_OFF_SETPOINT_C)
    add_temp_override(payload, TSUP_EMI_HEA_NZ, HEATING_OFF_SETPOINT_C)
    add_temp_override(payload, TSUP_EMI_HEA_SZ, HEATING_OFF_SETPOINT_C)

    if mech >= MECHANICAL_THRESHOLD:
        add_temp_override(payload, TSUP_AHU_NZ, AHU_SUPPLY_MECH_COOLING_C)
        add_temp_override(payload, TSUP_AHU_SZ, AHU_SUPPLY_MECH_COOLING_C)
    else:
        add_temp_override(payload, TSUP_AHU_NZ, AHU_SUPPLY_FREE_COOLING_C)
        add_temp_override(payload, TSUP_AHU_SZ, AHU_SUPPLY_FREE_COOLING_C)

    for k in COOLING_OPERATION_KEYS:
        add_override(payload, k, mech)

    for k in HEATING_OFF_KEYS:
        add_override(payload, k, 0.0)

    for k in AHU_FAN_KEYS:
        add_override(payload, k, fan)

    bypass = fan if mech < MECHANICAL_THRESHOLD else 0.0
    add_override(payload, BYPASS_NZ, bypass)
    add_override(payload, BYPASS_SZ, bypass)

    return payload


def extract_state(payload):
    """从 BOPTEST payload 提取温度、功率、电费和舒适度状态。"""
    time_s = float(payload["time"])
    hour = get_hour_of_day(time_s)
    dow = get_day_of_week(time_s)
    occupied = is_occupied(time_s)

    tn_c = k_to_c(safe_get(payload, ZONE_NZ_KEY, np.nan))
    ts_c = k_to_c(safe_get(payload, ZONE_SZ_KEY, np.nan))
    tout_c = k_to_c(safe_get(payload, WEATHER_TEMP_KEY, np.nan))
    solar = safe_get(payload, SOLAR_KEY, 0.0)

    zone_values = [tn_c, ts_c]
    zone_avg = float(np.nanmean(zone_values))
    zone_max = float(np.nanmax(zone_values))
    zone_min = float(np.nanmin(zone_values))

    lower_c, upper_c = get_comfort_bounds(time_s)
    hot_discomfort, cold_discomfort, comfort_violation = calc_comfort_violation(zone_values, lower_c, upper_c)

    cooling_power_w = get_power_sum(payload, COOLING_POWER_KEYS)
    heating_power_w = get_power_sum(payload, HEATING_POWER_KEYS)
    fan_power_w = get_power_sum(payload, FAN_POWER_KEYS)
    total_power_w = get_power_sum(payload, ALL_POWER_KEYS)

    energy_kwh = total_power_w * BOPTEST_STEP / 3600.0 / 1000.0

    tou_period, tou_price = get_tou_price_from_time(time_s)
    tou_cost = energy_kwh * tou_price

    return {
        "time_s": time_s,
        "hour_of_day": hour,
        "day_of_week": dow,
        "occupied": int(occupied),

        "TZon_North_C": tn_c,
        "TZon_South_C": ts_c,
        "zone_temp_avg_C": zone_avg,
        "zone_temp_max_C": zone_max,
        "zone_temp_min_C": zone_min,
        "zone_temperatures_C": zone_values,

        "comfort_lower_C": lower_c,
        "comfort_upper_C": upper_c,
        "comfort_violation_K2": comfort_violation,
        "hot_discomfort_K2": hot_discomfort,
        "cold_discomfort_K2": cold_discomfort,
        "comfort_violation_flag": int(comfort_violation > 0.0),

        "outdoor_temp_C": tout_c,
        "solar_global_W_m2": solar,

        "cooling_power_W": cooling_power_w,
        "heating_power_W": heating_power_w,
        "fan_power_W": fan_power_w,
        "total_hvac_power_W": total_power_w,

        "energy_kWh": energy_kwh,
        "tou_period": tou_period,
        "tou_price_$_per_kWh": tou_price,
        "step_electricity_cost_$": tou_cost,
    }


def make_observation(payload):
    """把当前状态转换为 SAC 使用的归一化 observation 向量。"""
    st = extract_state(payload)

    time_s = st["time_s"]
    hour = st["hour_of_day"]
    dow = st["day_of_week"]

    _, price_now = get_tou_price_from_time(time_s)
    f_prices = future_price_features(time_s, BOPTEST_STEP)

    t_next_occ = time_to_next_occupied_h(time_s, BOPTEST_STEP)

    obs = np.array([
        (st["TZon_North_C"] - ZONE_TEMP_CENTER_C) / ZONE_TEMP_SCALE_C,
        (st["TZon_South_C"] - ZONE_TEMP_CENTER_C) / ZONE_TEMP_SCALE_C,
        (st["outdoor_temp_C"] - OUTDOOR_TEMP_CENTER_C) / OUTDOOR_TEMP_SCALE_C,
        st["solar_global_W_m2"] / SOLAR_SCALE,

        np.sin(2.0 * np.pi * hour / 24.0),
        np.cos(2.0 * np.pi * hour / 24.0),
        np.sin(2.0 * np.pi * dow / 7.0),
        np.cos(2.0 * np.pi * dow / 7.0),

        float(st["occupied"]),
        price_now / MAX_TOU_PRICE,

        f_prices[0] / MAX_TOU_PRICE,
        f_prices[1] / MAX_TOU_PRICE,
        f_prices[2] / MAX_TOU_PRICE,
        f_prices[3] / MAX_TOU_PRICE,
        f_prices[4] / MAX_TOU_PRICE,
        f_prices[5] / MAX_TOU_PRICE,

        min(t_next_occ, TIME_TO_NEXT_OCCUPIED_CLIP_H) / TIME_TO_NEXT_OCCUPIED_CLIP_H,
    ], dtype=np.float32)

    obs = np.nan_to_num(obs, nan=OBS_NAN_VALUE, posinf=OBS_POSINF_VALUE, neginf=OBS_NEGINF_VALUE)
    obs = np.clip(obs, OBS_CLIP_LOW, OBS_CLIP_HIGH)

    return obs


class SimpleHydronicTOUEnv(gym.Env):
    """simple_hydronic TOU 控制任务的 Gymnasium 环境。"""
    metadata = {"render_modes": []}

    def __init__(self, algo_name="rl", training=True, reward_mode=None, comfort_weight=None):
        """初始化对象并保存训练过程中需要的状态。"""
        super().__init__()

        self.algo_name = algo_name
        self.training = training
        self.reward_mode = reward_mode or REWARD_MODE
        self.comfort_weight = COMFORT_WEIGHT if comfort_weight is None else float(comfort_weight)

        self.testid = select_testcase()
        print(f"[{self.algo_name}] testid = {self.testid}")

        set_step(self.testid)

        self.inputs_meta = get_inputs_metadata(self.testid)

        self.action_space = spaces.Box(
            low=np.array([ACTION_LOW, ACTION_LOW, ACTION_LOW, ACTION_LOW], dtype=np.float32),
            high=np.array([ACTION_HIGH, ACTION_HIGH, ACTION_HIGH, ACTION_HIGH], dtype=np.float32),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=OBS_CLIP_LOW,
            high=OBS_CLIP_HIGH,
            shape=(OBS_SHAPE,),
            dtype=np.float32,
        )

        self.payload = None
        self.rl_step = 0
        self.episode_index = 0

        self.ep_reward = 0.0
        self.ep_cost = 0.0
        self.ep_comfort = 0.0
        self.ep_energy = 0.0
        self.ep_comfort_violation_steps = 0
        self.ep_super_peak_cost = 0.0
        self.ep_super_peak_energy = 0.0

        self.completed_episodes = []

    def reset(self, *, seed=None, options=None):
        """重置 Gym 环境并返回初始 observation。"""
        super().reset(seed=seed)

        self.payload = initialize_case(self.testid)
        self.rl_step = 0
        self.episode_index += 1

        self.ep_reward = 0.0
        self.ep_cost = 0.0
        self.ep_comfort = 0.0
        self.ep_energy = 0.0
        self.ep_comfort_violation_steps = 0
        self.ep_super_peak_cost = 0.0
        self.ep_super_peak_energy = 0.0

        obs = make_observation(self.payload)
        info = {}

        return obs, info

    def step(self, action):
        """执行一个 RL action，推进多个 BOPTEST step 并累计 reward。"""
        mapped = map_action(action)
        control_payload = build_control_payload(mapped)
        control_payload = filter_payload_by_inputs(control_payload, self.inputs_meta)

        total_reward = 0.0
        total_cost = 0.0
        total_comfort = 0.0
        total_energy = 0.0
        comfort_violation_steps = 0
        super_peak_cost = 0.0
        super_peak_energy = 0.0

        for _ in range(ACTION_REPEAT):
            self.payload = advance_case(self.testid, control_payload)
            st = extract_state(self.payload)

            step_cost = st["step_electricity_cost_$"]
            step_comfort = st["comfort_violation_K2"]

            step_reward = calculate_step_reward(
                step_cost=step_cost,
                energy_kwh=st["energy_kWh"],
                tou_period=st["tou_period"],
                occupied=bool(st["occupied"]),
                hot_discomfort=st["hot_discomfort_K2"],
                comfort_violation=step_comfort,
                zone_max_c=st["zone_temp_max_C"],
                reward_mode=self.reward_mode,
                comfort_weight=self.comfort_weight,
                cold_discomfort=st["cold_discomfort_K2"],
                zone_temperatures_c=st["zone_temperatures_C"],
                current_hour_h=st["hour_of_day"],
            )

            total_reward += step_reward
            total_cost += step_cost
            total_comfort += step_comfort
            total_energy += st["energy_kWh"]

            if step_comfort > 0:
                comfort_violation_steps += 1

            if st["tou_period"] == "super_peak":
                super_peak_cost += step_cost
                super_peak_energy += st["energy_kWh"]

        self.rl_step += 1

        self.ep_reward += total_reward
        self.ep_cost += total_cost
        self.ep_comfort += total_comfort
        self.ep_energy += total_energy
        self.ep_comfort_violation_steps += comfort_violation_steps
        self.ep_super_peak_cost += super_peak_cost
        self.ep_super_peak_energy += super_peak_energy

        terminated = self.rl_step >= N_RL_STEPS_PER_EPISODE
        truncated = False

        obs = make_observation(self.payload)

        info = {
            "rl_step": self.rl_step,
            "cost": total_cost,
            "comfort": total_comfort,
            "energy_kWh": total_energy,
            "comfort_violation_steps": comfort_violation_steps,
            "mechanical_cooling_on": mapped["mechanical_cooling_on"],
            "fan_ratio": mapped["fan_ratio"],
            "tzmax_c": mapped["tzmax_c"],
            "tprocoo_c": mapped["tprocoo_c"],
        }

        if terminated:
            ep_summary = {
                "algo": self.algo_name,
                "episode": len(self.completed_episodes) + 1,
                "episode_reward": self.ep_reward,
                "tou_total_cost": self.ep_cost,
                "total_energy_kWh": self.ep_energy,
                "total_comfort_violation_K2": self.ep_comfort,
                "comfort_violation_hours": self.ep_comfort_violation_steps * BOPTEST_STEP / 3600.0,
                "super_peak_cost": self.ep_super_peak_cost,
                "super_peak_energy_kWh": self.ep_super_peak_energy,
                "avg_effective_price": self.ep_cost / self.ep_energy if self.ep_energy > 0 else np.nan,
            }

            self.completed_episodes.append(ep_summary)

            print(
                f"[{self.algo_name}] episode {ep_summary['episode']:02d} finished | "
                f"cost={ep_summary['tou_total_cost']:.2f}, "
                f"energy={ep_summary['total_energy_kWh']:.2f}, "
                f"comfort={ep_summary['total_comfort_violation_K2']:.2f}, "
                f"vio_h={ep_summary['comfort_violation_hours']:.2f}, "
                f"reward={ep_summary['episode_reward']:.2f}"
            )

        return obs, float(total_reward), terminated, truncated, info
