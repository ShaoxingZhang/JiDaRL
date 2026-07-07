"""封装 simple_hydronic 训练过程中使用的 BOPTEST HTTP API 调用。管怎么通过 HTTP API 操作 BOPTEST testcase"""
import time

import requests
from requests.adapters import HTTPAdapter

from envs import boptest_runtime
from utils.config_loader import load_config


_CONFIG = load_config()
_API = _CONFIG["boptest"]["api"]

SESSION = requests.Session()
SESSION.trust_env = False
SESSION.mount("http://", HTTPAdapter(pool_connections=1, pool_maxsize=4))


def unwrap_payload(resp_json):
    """从 BOPTEST 响应中取出 payload 或 result 内容。"""
    if isinstance(resp_json, dict):
        if "payload" in resp_json:
            return resp_json["payload"]
        if "result" in resp_json:
            return resp_json["result"]
    return resp_json


def request_json(api_url, method, path, json_body=None, timeout=None):
    """发送 BOPTEST HTTP 请求并返回 JSON 结果。"""
    if timeout is None:
        timeout = float(_API["request_timeout_s"])
    url = f"{api_url}{path}"

    if method.lower() == "get":
        r = SESSION.get(url, timeout=timeout)
    elif method.lower() == "post":
        r = SESSION.post(url, json=json_body, timeout=timeout)
    elif method.lower() == "put":
        r = SESSION.put(url, json=json_body, timeout=timeout)
    else:
        raise ValueError(method)

    r.raise_for_status()

    try:
        return r.json()
    except Exception:
        return {}


def wait_api_ready(api_url, timeout_s=None):
    """轮询 BOPTEST API，直到服务 ready 或超时。"""
    if timeout_s is None:
        timeout_s = int(_API["wait_ready_timeout_s"])
    return boptest_runtime.wait_api_ready(
        timeout_s=timeout_s,
        base_url=api_url,
    )


def select_testcase(api_url, testcase_name, max_retries=None):
    """调用 BOPTEST API 选择 testcase 并返回 testid。"""
    if max_retries is None:
        max_retries = int(_API["select_retries"])

    for i in range(1, max_retries + 1):
        try:
            print(f"Selecting testcase {testcase_name}, attempt {i}/{max_retries}")
            data = request_json(api_url, "post", f"/testcases/{testcase_name}/select", timeout=float(_API["select_timeout_s"]))
            payload = unwrap_payload(data)

            if isinstance(payload, dict) and "testid" in payload:
                return payload["testid"]
            if isinstance(data, dict) and "testid" in data:
                return data["testid"]
            if isinstance(payload, str):
                return payload

            raise RuntimeError(f"Cannot parse testid: {data}")

        except Exception as e:
            print("[WARN] select failed:", e)
            time.sleep(float(_API["select_retry_sleep_s"]))

    raise RuntimeError("Failed to select testcase.")


def set_step(api_url, testid, boptest_step):
    """设置 BOPTEST 仿真步长。"""
    for method in ["put", "post"]:
        try:
            request_json(api_url, method, f"/step/{testid}", {"step": boptest_step}, timeout=float(_API["set_step_timeout_s"]))
            print("Step set to", boptest_step)
            return
        except Exception as e:
            print(f"[WARN] {method.upper()} /step failed:", e)

    raise RuntimeError("Failed to set step.")


def initialize_case(api_url, testid, start_time_s, warmup_period_s):
    """初始化 BOPTEST testcase 到指定起始时间。"""
    body = {
        "start_time": start_time_s,
        "warmup_period": warmup_period_s,
    }

    for method in ["put", "post"]:
        try:
            data = request_json(api_url, method, f"/initialize/{testid}", body, timeout=float(_API["initialize_timeout_s"]))
            payload = unwrap_payload(data)

            if isinstance(payload, dict) and "time" in payload:
                return payload
            if isinstance(data, dict) and "time" in data:
                return data

        except Exception as e:
            last_error = e
            print(f"[WARN] initialize {method} failed:", e)

    raise RuntimeError(f"Failed to initialize: {last_error}")


def advance_case(api_url, testid, control_payload):
    """用控制 payload 推进一步 BOPTEST 仿真。"""
    data = request_json(api_url, "post", f"/advance/{testid}", control_payload, timeout=float(_API["advance_timeout_s"]))
    payload = unwrap_payload(data)

    if not isinstance(payload, dict):
        raise RuntimeError(f"Cannot parse advance payload: {data}")

    return payload


def get_inputs_metadata(api_url, testid):
    """读取 testcase 支持的输入变量元数据。"""
    for path in [f"/inputs/{testid}", f"/inputs/{testid}/"]:
        try:
            data = request_json(api_url, "get", path, timeout=float(_API["inputs_timeout_s"]))
            payload = unwrap_payload(data)
            if isinstance(payload, dict):
                return payload
        except Exception as e:
            print("[WARN] input metadata query failed:", path, e)
    return {}


def filter_payload_by_inputs(control_payload, inputs_meta):
    """过滤控制 payload，只保留 testcase 支持的输入 key。"""
    if not inputs_meta:
        return control_payload

    return {k: v for k, v in control_payload.items() if k in inputs_meta}
