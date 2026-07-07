"""根据 YAML 中的 TOU 电价表计算当前电价时段和电价。"""
from utils.config_loader import load_config
from utils.time_utils import get_hour_of_day


_CONFIG = load_config()
_PRICING = _CONFIG["pricing"]
_PERIODS = _PRICING["periods"]
MAX_TOU_PRICE = float(_PRICING["max_price"])


def get_tou_period_and_price(hour):
    """根据小时判断 TOU 时段并返回对应电价。"""
    for name in ["super_peak", "peak"]:
        period = _PERIODS[name]
        for start_h, end_h in period["ranges"]:
            if float(start_h) <= hour < float(end_h):
                return name, float(period["price"])

    return "off_peak", float(_PERIODS["off_peak"]["price"])


def get_tou_price_from_time(time_s):
    """根据仿真秒数计算当前 TOU 时段和电价。"""
    hour = get_hour_of_day(time_s)
    return get_tou_period_and_price(hour)
