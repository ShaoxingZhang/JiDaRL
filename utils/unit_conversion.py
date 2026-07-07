"""提供摄氏度和开尔文之间的单位转换工具。"""
import numpy as np
import pandas as pd


def c_to_k(c):
    """把摄氏温度转换为开尔文温度。"""
    return float(c) + 273.15


def k_to_c(k):
    """把开尔文温度转换为摄氏温度，并处理缺失值。"""
    if k is None or pd.isna(k):
        return np.nan
    return float(k) - 273.15
