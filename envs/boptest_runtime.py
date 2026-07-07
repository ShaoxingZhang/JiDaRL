"""管理 BOPTEST 服务本身，管 BOPTEST 服务有没有正常启动，负责 BOPTEST Docker 服务重置、API ready 检查和 testcase provision。"""
import os
import subprocess
import time
from pathlib import Path

import requests

from utils.config_loader import load_config


_CONFIG = load_config()
_BOPTEST = _CONFIG["boptest"]
_RESET = _BOPTEST["reset"]

DEFAULT_BASE_URL = _BOPTEST["api_url"]
DEFAULT_COMPOSE_DIR = Path(_BOPTEST["compose_dir"])
DEFAULT_TESTCASE_TO_VERIFY = _BOPTEST["testcase_to_verify"]

SESSION = requests.Session()
SESSION.trust_env = False


def get_compose_dir():
    """返回 BOPTEST docker compose 目录，优先使用环境变量覆盖。"""
    return Path(os.environ.get("BOPTEST_COMPOSE_DIR", DEFAULT_COMPOSE_DIR))


def run_cmd(cmd, timeout=None, check=False, cwd=None):
    """在 compose 目录下执行 shell 命令并打印输出。"""
    if timeout is None:
        timeout = int(_RESET["default_command_timeout_s"])
    work_dir = Path(cwd) if cwd is not None else get_compose_dir()
    print(f"\n>>> {cmd}")

    try:
        result = subprocess.run(
            cmd,
            shell=True,
            cwd=work_dir,
            text=True,
            capture_output=True,
            timeout=timeout,
        )

        if result.stdout:
            print(result.stdout)

        if result.stderr:
            print(result.stderr)

        if check and result.returncode != 0:
            raise RuntimeError(f"Command failed: {cmd}")

        return result.returncode == 0

    except subprocess.TimeoutExpired:
        print(f"Command timeout after {timeout}s: {cmd}")
        return False


def wait_api_ready(timeout_s=None, base_url=DEFAULT_BASE_URL):
    """轮询 BOPTEST API，直到服务 ready 或超时。"""
    if timeout_s is None:
        timeout_s = int(_RESET["wait_api_default_timeout_s"])

    print("Waiting for BOPTEST API...")

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            r = SESSION.get(f"{base_url}/testcases", timeout=float(_RESET["api_request_timeout_s"]))
            if r.status_code == 200:
                print("BOPTEST API is ready.")
                return True
        except Exception:
            pass

        time.sleep(float(_RESET["api_poll_sleep_s"]))

    return False


def reset_boptest_services(
    base_url=DEFAULT_BASE_URL,
    testcase_to_verify=DEFAULT_TESTCASE_TO_VERIFY,
):
    """重置 BOPTEST 相关服务并确认 testcase 可用。"""
    print("\n====================================================")
    print("Resetting BOPTEST services before select")
    print("====================================================")

    if not wait_api_ready(timeout_s=int(_RESET["initial_ready_timeout_s"]), base_url=base_url):
        print("BOPTEST API not ready. Starting services in background...")
        run_cmd(
            _RESET["start_services_command"],
            timeout=int(_RESET["start_services_timeout_s"]),
            check=False,
        )
        time.sleep(float(_RESET["start_services_sleep_s"]))

    ok_flush = run_cmd(
        _RESET["redis_flush_command"],
        timeout=int(_RESET["redis_flush_timeout_s"]),
        check=False,
    )

    if not ok_flush:
        print("Redis FLUSHALL failed or timed out. Doing hard restart...")
        run_cmd(_RESET["docker_down_command"], timeout=int(_RESET["docker_down_timeout_s"]), check=False)
        run_cmd(
            _RESET["start_services_command"],
            timeout=int(_RESET["hard_restart_timeout_s"]),
            check=False,
        )
        time.sleep(float(_RESET["hard_restart_sleep_s"]))
    else:
        print("Redis flushed successfully. Restarting web/worker/redis...")
        run_cmd(_RESET["restart_services_command"], timeout=int(_RESET["restart_services_timeout_s"]), check=False)
        time.sleep(float(_RESET["restart_services_sleep_s"]))

    if not wait_api_ready(timeout_s=int(_RESET["post_reset_ready_timeout_s"]), base_url=base_url):
        raise RuntimeError("BOPTEST API is not ready after reset.")

    try:
        r = SESSION.get(f"{base_url}/testcases", timeout=float(_RESET["testcase_query_timeout_s"]))
        if testcase_to_verify and testcase_to_verify not in r.text:
            print(f"{testcase_to_verify} not found. Running provision...")
            run_cmd(_RESET["provision_command"], timeout=int(_RESET["provision_timeout_s"]), check=False)
            time.sleep(float(_RESET["provision_sleep_s"]))
    except Exception as e:
        print(f"Could not verify testcase list: {e}")

    print("BOPTEST reset completed.")
