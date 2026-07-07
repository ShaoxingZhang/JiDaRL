"""读取 simple_hydronic 9-3D SAC YAML 配置，并解析相对路径。"""
import os
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "simple_hydronic_9_3d_sac.yaml"
CONFIG_ENV_VAR = "RL_SMART_BUILDINGS_CONFIG"
LEGACY_CONFIG_ENV_VAR = "SAC_SIMPLE_HYDRONIC_CONFIG"

_CONFIG_CACHE = {}


def get_config_path(config_path=None):
    configured_path = config_path or os.environ.get(CONFIG_ENV_VAR) or os.environ.get(LEGACY_CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH
    path = Path(configured_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_config(config_path=None):
    """读取并缓存 YAML 配置文件。"""
    path = get_config_path(config_path)

    if path not in _CONFIG_CACHE:
        with path.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        _CONFIG_CACHE[path] = config

    return _CONFIG_CACHE[path]


def project_path(value):
    """把相对路径解析到项目根目录下。"""
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def sac_path(value):
    """兼容旧代码的项目根目录路径解析。"""
    return project_path(value)
