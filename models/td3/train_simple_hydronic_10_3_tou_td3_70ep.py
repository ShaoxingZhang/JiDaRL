from datetime import datetime
from pathlib import Path
import os
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TD3_CONFIG_PATH = PROJECT_ROOT / "configs" / "simple_hydronic_10_3_td3.yaml"
if "RL_SMART_BUILDINGS_CONFIG" not in os.environ:
    os.environ["RL_SMART_BUILDINGS_CONFIG"] = str(DEFAULT_TD3_CONFIG_PATH)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise

from common import simple_hydronic_eval as eval_utils
from envs import boptest_runtime
import envs.simple_hydronic_env as hydronic
from utils.config_loader import get_config_path, load_config, project_path
from utils.run_metadata import write_run_metadata
from utils.terminal_logging import format_elapsed_time, tee_terminal_output


# ============================================================
# 10-3: TD3 staged training, 10 + 10 + 50 episodes
#
# Purpose:
#   Build a TD3 counterpart comparable with the SAC/PPO staged routes:
#
#   SAC route:
#       9-3B: 10 episodes, comfort_weight = 5
#       9-3C: +10 episodes, comfort_weight = 10
#       9-3D: +50 episodes, comfort_weight = 10
#
#   PPO route:
#       10-1A: 10 episodes, comfort_weight = 5
#       10-1B: +10 episodes, comfort_weight = 10
#       10-1C: +50 episodes, comfort_weight = 10
#
#   TD3 route:
#       10-3A: 10 episodes, comfort_weight = 5
#       10-3B: +10 episodes, comfort_weight = 10
#       10-3C: +50 episodes, comfort_weight = 10
#
# Reward:
#   Uses legacy TD3 reward: -TOU cost - comfort_weight * comfort_violation.
#   Stage comfort_weight values are applied during training.
#
# Case:
#   multizone_office_simple_hydronic
#
# Period:
#   Jun 1 - Aug 31, 92 days
#
# Action:
#   Same 4 high-level supervisory actions as 9-3:
#       mechanical_cooling_on
#       fan_ratio
#       tzmax_c
#       tprocoo_c
#
# Outputs:
#   - stage model files
#   - stage training logs
#   - checkpoint models every 10 episodes in stage C
#   - deterministic evaluation details for all candidate TD3 models
#   - evaluation summary CSV
# ============================================================


_CONFIG = load_config()
_RESET = _CONFIG["boptest"]["reset"]
_REPORTING = _CONFIG["reporting"]
_TD3 = _CONFIG["td3"]
_TD3_HYPERPARAMS = _TD3["hyperparameters"]
_TD3_OUTPUT = _TD3["output"]
_TD3_STAGES = list(_TD3["stages"])
_TD3_EVAL = _TD3["evaluation"]
_TD3_REPORTING = _TD3["reporting"]

SCRIPT_NAME = Path(__file__).stem
ALGORITHM_NAME = Path(__file__).parent.name
OUTPUT_ROOT = project_path(_CONFIG.get("project", {}).get("output_dir", "result"))

POST_RESET_SLEEP_S = float(_RESET["post_reset_sleep_s"])
RESET_READY_TIMEOUT_S = int(_RESET["ready_timeout_s"])
DISPLAY_WIDTH = int(_REPORTING["display_width"])


# ============================================================
# Output paths
# ============================================================
def create_run_paths():
    run_id = datetime.now().strftime(_TD3_OUTPUT["run_id_format"])
    run_dir = OUTPUT_ROOT / ALGORITHM_NAME / SCRIPT_NAME / run_id

    stage_models = {}
    stage_train_logs = {}
    for stage in _TD3_STAGES:
        stage_key = stage["key"]
        stage_models[stage_key] = run_dir / stage["model_file"]
        stage_train_logs[stage_key] = run_dir / stage["train_log_file"]

    return {
        "run_dir": run_dir,
        "terminal_log": run_dir / "terminal_output.log",
        "checkpoint_dir": run_dir / _TD3_OUTPUT["checkpoint_dir"],
        "eval_dir": run_dir / _TD3_OUTPUT["eval_dir"],
        "stage_models": stage_models,
        "stage_train_logs": stage_train_logs,
        "train_log_all": run_dir / _TD3_OUTPUT["all_train_log"],
        "eval_summary": run_dir / _TD3_OUTPUT["eval_summary"],
        "metadata_dir": run_dir / "metadata",
        "metadata_json": run_dir / "metadata" / "run_metadata.json",
        "config_snapshot": run_dir / "metadata" / "config_snapshot.yaml",
    }


def ensure_parent(path):
    path.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# BOPTEST reset helper
# ============================================================
def reset_boptest_if_possible(stage_name):
    print(f"\n[INFO] Reset BOPTEST before {stage_name}.")

    try:
        boptest_runtime.reset_boptest_services(
            base_url=hydronic.API_URL,
            testcase_to_verify=hydronic.TESTCASE_NAME,
        )
        time.sleep(POST_RESET_SLEEP_S)
    except Exception as e:
        print("[WARN] reset_boptest_services failed:", e)

    if not boptest_runtime.wait_api_ready(
        timeout_s=RESET_READY_TIMEOUT_S,
        base_url=hydronic.API_URL,
    ):
        raise RuntimeError("BOPTEST API is not ready after reset.")


# ============================================================
# Training helpers
# ============================================================
def total_timesteps_for_episodes(n_episodes):
    return int(n_episodes) * hydronic.N_RL_STEPS_PER_EPISODE


def set_td3_learning_rate(model, lr):
    model.learning_rate = lr
    model.lr_schedule = lambda _: lr


def make_action_noise(env, sigma):
    n_actions = env.action_space.shape[0]
    return NormalActionNoise(
        mean=[0.0] * n_actions,
        sigma=[float(sigma)] * n_actions,
    )


def build_new_td3(env, stage_config):
    action_noise = make_action_noise(env, stage_config["action_noise_sigma"])

    model = TD3(
        _TD3["policy"],
        env,

        learning_rate=float(stage_config["learning_rate"]),
        buffer_size=int(_TD3_HYPERPARAMS["buffer_size"]),
        learning_starts=int(_TD3_HYPERPARAMS["learning_starts"]),
        batch_size=int(_TD3_HYPERPARAMS["batch_size"]),
        tau=float(_TD3_HYPERPARAMS["tau"]),
        gamma=float(_TD3_HYPERPARAMS["gamma"]),

        train_freq=tuple(_TD3_HYPERPARAMS["train_freq"]),
        gradient_steps=int(_TD3_HYPERPARAMS["gradient_steps"]),

        action_noise=action_noise,

        policy_delay=int(_TD3_HYPERPARAMS["policy_delay"]),
        target_policy_noise=float(_TD3_HYPERPARAMS["target_policy_noise"]),
        target_noise_clip=float(_TD3_HYPERPARAMS["target_noise_clip"]),

        verbose=int(_TD3_HYPERPARAMS["verbose"]),
        seed=hydronic.SEED,
    )

    return model


# ============================================================
# Checkpoint callback
# ============================================================
class EpisodeCheckpointCallback(BaseCallback):
    """
    Save TD3 model and stage episode log every N episodes.
    """

    def __init__(
        self,
        raw_env,
        checkpoint_dir,
        stage_key,
        save_every_episodes,
        model_template,
        log_template,
        verbose=1,
    ):
        super().__init__(verbose=verbose)
        self.raw_env = raw_env
        self.checkpoint_dir = checkpoint_dir
        self.stage_key = stage_key
        self.save_every_episodes = save_every_episodes
        self.model_template = model_template
        self.log_template = log_template
        self.next_save_episode = save_every_episodes

    def _on_step(self) -> bool:
        current_episodes = len(self.raw_env.completed_episodes)

        if current_episodes >= self.next_save_episode:
            ep = self.next_save_episode

            model_path = self.checkpoint_dir / self.model_template.format(
                stage_key=self.stage_key,
                episode=ep,
            )
            log_path = self.checkpoint_dir / self.log_template.format(
                stage_key=self.stage_key,
                episode=ep,
            )

            ensure_parent(model_path)
            self.model.save(model_path)

            episode_df = pd.DataFrame(self.raw_env.completed_episodes)
            ensure_parent(log_path)
            episode_df.to_csv(log_path, index=False, encoding="utf-8-sig")

            print("\n====================================================")
            print(f"[CHECKPOINT] Saved {self.stage_key} at stage episode {ep}")
            print(model_path)
            print(log_path)
            print("====================================================")

            self.next_save_episode += self.save_every_episodes

        return True


def add_stage_metadata(ep_df, stage_config, cumulative_episode_offset):
    if ep_df is None or len(ep_df) == 0:
        return pd.DataFrame()

    out = ep_df.copy()
    out["stage"] = stage_config["metadata_stage_name"]
    out["stage_episode"] = out["episode"]
    out["comfort_weight"] = float(stage_config["comfort_weight_stage"])
    out["cumulative_td3_episode"] = out["stage_episode"] + cumulative_episode_offset
    out["note"] = _TD3["metadata_note"]

    return out


# ============================================================
# Stage training
# ============================================================
def train_stage(stage_config, previous_model_path, run_paths):
    stage_key = stage_config["key"]
    stage_label = stage_config["label"]
    episodes = int(stage_config["episodes"])

    print("\n====================================================")
    print(
        f"{stage_label}: TD3 stage, "
        f"episodes={episodes}, "
        f"comfort_weight label={stage_config['comfort_weight_stage']}"
    )
    print("====================================================")

    reset_boptest_if_possible(f"{stage_label} TD3 training")

    env = hydronic.SimpleHydronicTOUEnv(
        algo_name=stage_config["env_algo_name"],
        training=True,
        reward_mode=_CONFIG["reward"]["mode"],
        comfort_weight=stage_config["comfort_weight_stage"],
    )

    if previous_model_path is None:
        model = build_new_td3(env, stage_config)
    else:
        model = TD3.load(
            previous_model_path,
            env=env,
            print_system_info=bool(_TD3["print_system_info"]),
        )
        set_td3_learning_rate(model, float(stage_config["learning_rate"]))
        model.action_noise = make_action_noise(env, stage_config["action_noise_sigma"])

    callback = None
    checkpoint = stage_config.get("checkpoint", {})
    if bool(checkpoint.get("enabled", False)):
        callback = EpisodeCheckpointCallback(
            raw_env=env,
            checkpoint_dir=run_paths["checkpoint_dir"],
            stage_key=stage_key,
            save_every_episodes=int(checkpoint["save_every_episodes"]),
            model_template=_TD3_OUTPUT["checkpoint_model_template"],
            log_template=_TD3_OUTPUT["checkpoint_log_template"],
            verbose=1,
        )

    model.learn(
        total_timesteps=total_timesteps_for_episodes(episodes),
        reset_num_timesteps=bool(stage_config["reset_num_timesteps"]),
        callback=callback,
    )

    model_path = run_paths["stage_models"][stage_key]
    train_log_path = run_paths["stage_train_logs"][stage_key]

    ensure_parent(model_path)
    model.save(model_path)

    ep = pd.DataFrame(env.completed_episodes)
    ensure_parent(train_log_path)
    ep.to_csv(train_log_path, index=False, encoding="utf-8-sig")

    print(f"Saved {stage_label} model:", model_path)
    print(f"Saved {stage_label} train log:", train_log_path)

    return model_path, ep


# ============================================================
# Candidate evaluation
# ============================================================
def format_stage_candidate_name(stage_config, cumulative_episodes):
    return _TD3_EVAL["stage_candidate_name_template"].format(
        stage_key=stage_config["key"],
        comfort_weight_stage=float(stage_config["comfort_weight_stage"]),
        stage_episodes=int(stage_config["episodes"]),
        cumulative_episodes=cumulative_episodes,
    )


def format_checkpoint_candidate_name(stage_config, checkpoint_episode, cumulative_episodes):
    return _TD3_EVAL["checkpoint_candidate_name_template"].format(
        stage_key=stage_config["key"],
        checkpoint_episode=checkpoint_episode,
        cumulative_episodes=cumulative_episodes,
    )


def format_final_candidate_name(cumulative_episodes):
    return _TD3_EVAL["final_candidate_name_template"].format(
        cumulative_episodes=cumulative_episodes,
    )


def checkpoint_model_path(run_paths, stage_config, checkpoint_episode):
    return run_paths["checkpoint_dir"] / _TD3_OUTPUT["checkpoint_model_template"].format(
        stage_key=stage_config["key"],
        episode=checkpoint_episode,
    )


def get_candidate_models(run_paths):
    candidates = []
    cumulative_episodes = 0
    final_stage = _TD3_STAGES[-1]

    for stage in _TD3_STAGES:
        cumulative_episodes += int(stage["episodes"])
        stage_key = stage["key"]

        if bool(_TD3_EVAL["include_stage_models"]) and stage is not final_stage:
            candidates.append({
                "name": format_stage_candidate_name(stage, cumulative_episodes),
                "path": run_paths["stage_models"][stage_key],
                "cumulative_td3_episode": cumulative_episodes,
                "comfort_weight_stage": float(stage["comfort_weight_stage"]),
            })

        checkpoint = stage.get("checkpoint", {})
        if bool(_TD3_EVAL["include_checkpoints"]) and bool(checkpoint.get("enabled", False)):
            save_every = int(checkpoint["save_every_episodes"])
            for checkpoint_episode in range(save_every, int(stage["episodes"]) + 1, save_every):
                candidates.append({
                    "name": format_checkpoint_candidate_name(
                        stage,
                        checkpoint_episode,
                        cumulative_episodes - int(stage["episodes"]) + checkpoint_episode,
                    ),
                    "path": checkpoint_model_path(run_paths, stage, checkpoint_episode),
                    "cumulative_td3_episode": cumulative_episodes - int(stage["episodes"]) + checkpoint_episode,
                    "comfort_weight_stage": float(stage["comfort_weight_stage"]),
                })

    if bool(_TD3_EVAL["include_final_model"]):
        total_episodes = sum(int(stage["episodes"]) for stage in _TD3_STAGES)
        candidates.append({
            "name": format_final_candidate_name(total_episodes),
            "path": run_paths["stage_models"][final_stage["key"]],
            "cumulative_td3_episode": total_episodes,
            "comfort_weight_stage": float(final_stage["comfort_weight_stage"]),
        })

    return candidates


def evaluate_candidates(run_paths):
    print("\n====================================================")
    print("Evaluate TD3 10-3 candidate models")
    print("====================================================")

    summaries = []

    for item in get_candidate_models(run_paths):
        name = item["name"]
        model_path = item["path"]

        if not model_path.exists():
            print("[SKIP] Missing model:", name)
            print(model_path)
            continue

        print("\n====================================================")
        print("Evaluating:", name)
        print(model_path)
        print("====================================================")

        reset_boptest_if_possible(f"evaluation of {name}")

        model = TD3.load(
            model_path,
            print_system_info=bool(_TD3["print_system_info"]),
        )

        detail_path = run_paths["eval_dir"] / _TD3_OUTPUT["eval_detail_template"].format(
            candidate_name=name,
        )

        _detail, summary = eval_utils.evaluate_model(
            model,
            name,
            detail_path,
        )

        summary["model_name"] = name
        summary["model_path"] = str(model_path)
        summary["detail_path"] = str(detail_path)
        summary["cumulative_td3_episode"] = item["cumulative_td3_episode"]
        summary["comfort_weight_stage"] = item["comfort_weight_stage"]

        summaries.append(summary)

        ensure_parent(run_paths["eval_summary"])
        pd.DataFrame(summaries).to_csv(
            run_paths["eval_summary"],
            index=False,
            encoding="utf-8-sig",
        )

    if not summaries:
        raise RuntimeError("No TD3 candidate models were evaluated.")

    summary_df = pd.DataFrame(summaries)

    first_cols = list(_TD3_REPORTING["summary_first_columns"])
    existing = [c for c in first_cols if c in summary_df.columns]
    rest = [c for c in summary_df.columns if c not in existing]
    summary_df = summary_df[existing + rest]

    ensure_parent(run_paths["eval_summary"])
    summary_df.to_csv(run_paths["eval_summary"], index=False, encoding="utf-8-sig")

    print("\nSaved TD3 10-3 evaluation summary:")
    print(run_paths["eval_summary"])

    return summary_df


# ============================================================
# Main
# ============================================================
def main():
    run_paths = create_run_paths()

    with tee_terminal_output(run_paths["terminal_log"]):
        run_started_at = time.monotonic()

        print("\n====================================================")
        print(_TD3["title"])
        print("TESTCASE:", hydronic.TESTCASE_NAME)
        print("N_DAYS:", hydronic.N_DAYS)
        print("N_RL_STEPS_PER_EPISODE:", hydronic.N_RL_STEPS_PER_EPISODE)
        print("Reward:", _TD3["reward_message"])
        print(_TD3["comfort_weight_message"])
        print("RUN_DIR:", run_paths["run_dir"])
        print("====================================================")

        if not boptest_runtime.wait_api_ready(
            timeout_s=RESET_READY_TIMEOUT_S,
            base_url=hydronic.API_URL,
        ):
            raise RuntimeError("BOPTEST API is not ready.")

        write_run_metadata(
            run_paths["run_dir"],
            config=_CONFIG,
            config_path=get_config_path(),
            algorithm_name=ALGORITHM_NAME,
            algorithm_section="td3",
            script_name=SCRIPT_NAME,
            run_paths=run_paths,
            extra_context={
                "stage_order": [stage["key"] for stage in _TD3_STAGES],
                "stage_comfort_weights": {
                    stage["key"]: stage["comfort_weight_stage"] for stage in _TD3_STAGES
                },
                "stage_action_noise_sigma": {
                    stage["key"]: stage["action_noise_sigma"] for stage in _TD3_STAGES
                },
            },
        )

        previous_model_path = None
        cumulative_episode_offset = 0
        stage_episode_frames = []

        for stage in _TD3_STAGES:
            stage_model_path, stage_ep = train_stage(stage, previous_model_path, run_paths)
            stage_episode_frames.append(
                add_stage_metadata(
                    stage_ep,
                    stage_config=stage,
                    cumulative_episode_offset=cumulative_episode_offset,
                )
            )
            cumulative_episode_offset += int(stage["episodes"])
            previous_model_path = stage_model_path

        all_ep = pd.concat(stage_episode_frames, ignore_index=True)
        ensure_parent(run_paths["train_log_all"])
        all_ep.to_csv(run_paths["train_log_all"], index=False, encoding="utf-8-sig")

        print("\nSaved all TD3 training episode log:")
        print(run_paths["train_log_all"])

        if bool(_TD3_EVAL["enabled"]):
            summary_df = evaluate_candidates(run_paths)
        else:
            summary_df = pd.DataFrame()

        print("\n====================================================")
        print(_TD3["final_message"])
        print("Saved models:")
        for stage in _TD3_STAGES:
            print(run_paths["stage_models"][stage["key"]])
        print("Checkpoint directory:")
        print(run_paths["checkpoint_dir"])
        print("Evaluation summary:")
        print(run_paths["eval_summary"])
        print("Evaluation detail directory:")
        print(run_paths["eval_dir"])
        print("Metadata files:")
        print(run_paths["config_snapshot"])
        print(run_paths["metadata_json"])
        print("====================================================")

        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", DISPLAY_WIDTH)

        if len(summary_df) > 0:
            show_cols = [c for c in _TD3_REPORTING["show_columns"] if c in summary_df.columns]
            sort_by = _TD3_REPORTING["sort_by"]

            print("\nTD3 10-3 evaluation summary:")
            print(summary_df[show_cols].sort_values(sort_by).to_string(index=False))

        print("\nLast training episodes:")
        tail_n = int(_TD3_REPORTING["tail_training_episodes"])
        if len(all_ep) > 0:
            print(all_ep.tail(tail_n).to_string(index=False))

        elapsed_s = time.monotonic() - run_started_at
        print("\nTotal training script time:", format_elapsed_time(elapsed_s))

if __name__ == "__main__":
    main()
