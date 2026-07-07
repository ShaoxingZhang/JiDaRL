"""提供 BOPTEST payload 读取、功率求和和 override 写入工具。"""
import numpy as np

from utils.unit_conversion import c_to_k


def safe_get(payload, key, default=np.nan):
    """从 payload 安全读取字段，异常或缺失时返回默认值。"""
    try:
        return payload.get(key, default)
    except Exception:
        return default


def get_power_sum(payload, keys):
    """汇总 payload 中多个功率字段的数值。"""
    return sum(float(safe_get(payload, k, 0.0)) for k in keys)


def activate_key(u_key):
    """根据 BOPTEST 输入 key 生成对应的 activate key。"""
    if not u_key.endswith("_u"):
        raise ValueError(f"Input key does not end with _u: {u_key}")
    return u_key[:-2] + "_activate"


def add_override(payload, u_key, value):
    """向控制 payload 写入 override 激活标志和值。"""
    payload[activate_key(u_key)] = 1
    payload[u_key] = float(value)


def add_temp_override(payload, u_key, temp_c):
    """把摄氏温度转换为开尔文后写入 override。"""
    add_override(payload, u_key, c_to_k(temp_c))
