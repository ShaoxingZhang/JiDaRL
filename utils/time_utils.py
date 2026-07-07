"""提供基于仿真秒数计算小时和星期的时间工具。"""
def get_hour_of_day(time_s):
    """根据仿真秒数计算一天中的小时。"""
    return (float(time_s) % 86400.0) / 3600.0


def get_day_of_week(time_s):
    """根据仿真秒数计算星期索引。"""
    return int(float(time_s) // 86400.0) % 7
