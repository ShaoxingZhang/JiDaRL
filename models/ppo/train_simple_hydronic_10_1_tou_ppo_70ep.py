from datetime import datetime
from pathlib import Path
import os
import shutil
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PPO_CONFIG_PATH = PROJECT_ROOT / "configs" / "simple_hydronic_10_1_ppo.yaml"
if "RL_SMART_BUILDINGS_CONFIG" not in os.environ:
    os.environ["RL_SMART_BUILDINGS_CONFIG"] = str(DEFAULT_PPO_CONFIG_PATH)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from common import simple_hydronic_eval as eval_utils
from envs import boptest_runtime
import envs.simple_hydronic_env as hydronic
from utils.config_loader import get_config_path, load_config, project_path
from utils.run_metadata import write_run_metadata
from utils.terminal_logging import format_elapsed_time, tee_terminal_output


_CONFIG = load_config()
_RESET = _CONFIG["boptest"]["reset"]
_REPORTING = _CONFIG["reporting"]
_PPO = _CONFIG["ppo"]
_PPO_HYPERPARAMS = _PPO["hyperparameters"]
_PPO_OUTPUT = _PPO["output"]
_PPO_STAGES = list(_PPO["stages"])
_PPO_EVAL = _PPO["evaluation"]
_PPO_REPORTING = _PPO["reporting"]

SCRIPT_NAME = Path(__file__).stem
ALGORITHM_NAME = Path(__file__).parent.name
OUTPUT_ROOT = project_path(_CONFIG.get("project", {}).get("output_dir", "result"))

POST_RESET_SLEEP_S = float(_RESET["post_reset_sleep_s"])
RESET_READY_TIMEOUT_S = int(_RESET["ready_timeout_s"])
DISPLAY_WIDTH = int(_REPORTING["display_width"])


def create_run_paths():
    run_id = datetime.now().strftime(_PPO_OUTPUT["run_id_format"])
    run_dir = OUTPUT_ROOT / ALGORITHM_NAME / SCRIPT_NAME / run_id

    stage_models = {}
    stage_train_logs = {}
    for stage in _PPO_STAGES:
        stage_key = stage["key"]
        stage_models[stage_key] = run_dir / stage["model_file"]
        stage_train_logs[stage_key] = run_dir / stage["train_log_file"]

    return {
        "run_dir": run_dir,
        "terminal_log": run_dir / "terminal_output.log",
        "checkpoint_dir": run_dir / _PPO_OUTPUT["checkpoint_dir"],
        "eval_dir": run_dir / _PPO_OUTPUT["eval_dir"],
        "stage_models": stage_models,
        "stage_train_logs": stage_train_logs,
        "train_log_all": run_dir / _PPO_OUTPUT["all_train_log"],
        "eval_summary": run_dir / _PPO_OUTPUT["eval_dir"] / _PPO_OUTPUT["eval_summary"],
        "metadata_dir": run_dir / "metadata",
        "metadata_json": run_dir / "metadata" / "run_metadata.json",
        "config_snapshot": run_dir / "metadata" / "config_snapshot.yaml",
    }


def ensure_parent(path):
    path.parent.mkdir(parents=True, exist_ok=True)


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


def total_timesteps_for_episodes(n_episodes):
    return int(n_episodes) * hydronic.N_RL_STEPS_PER_EPISODE


def set_ppo_learning_rate(model, lr):
    model.learning_rate = lr
    model.lr_schedule = lambda _: lr


def build_new_ppo(env, stage_config):
    return PPO(
        _PPO["policy"],
        env,
        learning_rate=float(stage_config["learning_rate"]),
        n_steps=int(_PPO_HYPERPARAMS["n_steps"]),
        batch_size=int(_PPO_HYPERPARAMS["batch_size"]),
        gamma=float(_PPO_HYPERPARAMS["gamma"]),
        gae_lambda=float(_PPO_HYPERPARAMS["gae_lambda"]),
        clip_range=float(_PPO_HYPERPARAMS["clip_range"]),
        ent_coef=float(_PPO_HYPERPARAMS["ent_coef"]),
        verbose=int(_PPO_HYPERPARAMS["verbose"]),
        seed=hydronic.SEED,
    )


class EpisodeCheckpointCallback(BaseCallback):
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
    out["cumulative_ppo_episode"] = out["stage_episode"] + cumulative_episode_offset
    out["note"] = _PPO["metadata_note"]

    return out


def should_reuse_legacy_stage_a(stage_config, previous_model_path):
    legacy_reuse = _PPO.get("legacy_reuse", {})

    return (
        previous_model_path is None
        and bool(stage_config.get("legacy_reuse_stage_a", False))
        and bool(legacy_reuse.get("enabled", False))
        and Path(legacy_reuse["source_model"]).exists()
    )


def reuse_legacy_stage_a(stage_config, run_paths):
    legacy_reuse = _PPO["legacy_reuse"]
    source_model = Path(legacy_reuse["source_model"])
    source_train_log = Path(legacy_reuse["source_train_log"])

    stage_key = stage_config["key"]
    model_path = run_paths["stage_models"][stage_key]
    train_log_path = run_paths["stage_train_logs"][stage_key]

    print("[INFO] Reusing existing 9-3A PPO model as 10-1A:")
    print(source_model)

    ensure_parent(model_path)
    shutil.copy(source_model, model_path)

    if source_train_log.exists():
        ep = pd.read_csv(source_train_log)
        ensure_parent(train_log_path)
        ep.to_csv(train_log_path, index=False, encoding="utf-8-sig")
    else:
        ep = pd.DataFrame()

    print(f"Saved {stage_config['label']} model:", model_path)
    print(f"Saved {stage_config['label']} train log:", train_log_path)

    return model_path, ep


def train_stage(stage_config, previous_model_path, run_paths):
    stage_key = stage_config["key"]
    stage_label = stage_config["label"]
    episodes = int(stage_config["episodes"])

    print("\n====================================================")
    print(
        f"{stage_label}: PPO stage, "
        f"episodes={episodes}, "
        f"comfort_weight label={stage_config['comfort_weight_stage']}"
    )
    print("====================================================")

    if should_reuse_legacy_stage_a(stage_config, previous_model_path):
        return reuse_legacy_stage_a(stage_config, run_paths)

    reset_boptest_if_possible(f"{stage_label} PPO training")

    env = hydronic.SimpleHydronicTOUEnv(
        algo_name=stage_config["env_algo_name"],
        training=True,
        reward_mode=_CONFIG["reward"]["mode"],
        comfort_weight=stage_config["comfort_weight_stage"],
    )

    if previous_model_path is None:
        model = build_new_ppo(env, stage_config)
    else:
        model = PPO.load(
            previous_model_path,
            env=env,
            print_system_info=bool(_PPO["print_system_info"]),
        )
        set_ppo_learning_rate(model, float(stage_config["learning_rate"]))

    callback = None
    checkpoint = stage_config.get("checkpoint", {})
    if bool(checkpoint.get("enabled", False)):
        callback = EpisodeCheckpointCallback(
            raw_env=env,
            checkpoint_dir=run_paths["checkpoint_dir"],
            stage_key=stage_key,
            save_every_episodes=int(checkpoint["save_every_episodes"]),
            model_template=_PPO_OUTPUT["checkpoint_model_template"],
            log_template=_PPO_OUTPUT["checkpoint_log_template"],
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


def format_stage_candidate_name(stage_config, cumulative_episodes):
    return _PPO_EVAL["stage_candidate_name_template"].format(
        stage_key=stage_config["key"],
        comfort_weight_stage=float(stage_config["comfort_weight_stage"]),
        stage_episodes=int(stage_config["episodes"]),
        cumulative_episodes=cumulative_episodes,
    )


def format_checkpoint_candidate_name(stage_config, checkpoint_episode, cumulative_episodes):
    return _PPO_EVAL["checkpoint_candidate_name_template"].format(
        stage_key=stage_config["key"],
        checkpoint_episode=checkpoint_episode,
        cumulative_episodes=cumulative_episodes,
    )


def format_final_candidate_name(cumulative_episodes):
    return _PPO_EVAL["final_candidate_name_template"].format(
        cumulative_episodes=cumulative_episodes,
    )


def checkpoint_model_path(run_paths, stage_config, checkpoint_episode):
    return run_paths["checkpoint_dir"] / _PPO_OUTPUT["checkpoint_model_template"].format(
        stage_key=stage_config["key"],
        episode=checkpoint_episode,
    )


def get_candidate_models(run_paths):
    candidates = []
    cumulative_episodes = 0
    final_stage = _PPO_STAGES[-1]

    for stage in _PPO_STAGES:
        cumulative_episodes += int(stage["episodes"])
        stage_key = stage["key"]

        if bool(_PPO_EVAL["include_stage_models"]) and stage is not final_stage:
            candidates.append({
                "name": format_stage_candidate_name(stage, cumulative_episodes),
                "path": run_paths["stage_models"][stage_key],
                "cumulative_ppo_episode": cumulative_episodes,
                "comfort_weight_stage": float(stage["comfort_weight_stage"]),
            })

        checkpoint = stage.get("checkpoint", {})
        if bool(_PPO_EVAL["include_checkpoints"]) and bool(checkpoint.get("enabled", False)):
            save_every = int(checkpoint["save_every_episodes"])
            for checkpoint_episode in range(save_every, int(stage["episodes"]) + 1, save_every):
                checkpoint_cumulative = cumulative_episodes - int(stage["episodes"]) + checkpoint_episode
                candidates.append({
                    "name": format_checkpoint_candidate_name(
                        stage,
                        checkpoint_episode,
                        checkpoint_cumulative,
                    ),
                    "path": checkpoint_model_path(run_paths, stage, checkpoint_episode),
                    "cumulative_ppo_episode": checkpoint_cumulative,
                    "comfort_weight_stage": float(stage["comfort_weight_stage"]),
                })

    if bool(_PPO_EVAL["include_final_model"]):
        total_episodes = sum(int(stage["episodes"]) for stage in _PPO_STAGES)
        candidates.append({
            "name": format_final_candidate_name(total_episodes),
            "path": run_paths["stage_models"][final_stage["key"]],
            "cumulative_ppo_episode": total_episodes,
            "comfort_weight_stage": float(final_stage["comfort_weight_stage"]),
        })

    return candidates


def evaluate_candidates(run_paths):
    print("\n====================================================")
    print("Evaluate PPO 10-1 candidate models")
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

        model = PPO.load(
            model_path,
            print_system_info=bool(_PPO["print_system_info"]),
        )

        detail_path = run_paths["eval_dir"] / _PPO_OUTPUT["eval_detail_template"].format(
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
        summary["cumulative_ppo_episode"] = item["cumulative_ppo_episode"]
        summary["comfort_weight_stage"] = item["comfort_weight_stage"]

        summaries.append(summary)

        ensure_parent(run_paths["eval_summary"])
        pd.DataFrame(summaries).to_csv(
            run_paths["eval_summary"],
            index=False,
            encoding="utf-8-sig",
        )

    if not summaries:
        raise RuntimeError("No PPO candidate models were evaluated.")

    summary_df = pd.DataFrame(summaries)

    first_cols = list(_PPO_REPORTING["summary_first_columns"])
    existing = [c for c in first_cols if c in summary_df.columns]
    rest = [c for c in summary_df.columns if c not in existing]
    summary_df = summary_df[existing + rest]

    ensure_parent(run_paths["eval_summary"])
    summary_df.to_csv(run_paths["eval_summary"], index=False, encoding="utf-8-sig")

    print("\nSaved PPO 10-1 evaluation summary:")
    print(run_paths["eval_summary"])

    return summary_df


def main():
    run_paths = create_run_paths()

    with tee_terminal_output(run_paths["terminal_log"]):
        run_started_at = time.monotonic()

        print("\n====================================================")
        print(_PPO["title"])
        print("TESTCASE:", hydronic.TESTCASE_NAME)
        print("N_DAYS:", hydronic.N_DAYS)
        print("N_RL_STEPS_PER_EPISODE:", hydronic.N_RL_STEPS_PER_EPISODE)
        print("PPO_N_STEPS:", _PPO_HYPERPARAMS["n_steps"])
        print("PPO_BATCH_SIZE:", _PPO_HYPERPARAMS["batch_size"])
        print("Reward:", _PPO["reward_message"])
        print(_PPO["comfort_weight_message"])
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
            algorithm_section="ppo",
            script_name=SCRIPT_NAME,
            run_paths=run_paths,
            extra_context={
                "stage_order": [stage["key"] for stage in _PPO_STAGES],
                "stage_comfort_weights": {
                    stage["key"]: stage["comfort_weight_stage"] for stage in _PPO_STAGES
                },
            },
        )

        previous_model_path = None
        cumulative_episode_offset = 0
        stage_episode_frames = []

        for stage in _PPO_STAGES:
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

        print("\nSaved all PPO training episode log:")
        print(run_paths["train_log_all"])

        if bool(_PPO_EVAL["enabled"]):
            summary_df = evaluate_candidates(run_paths)
        else:
            summary_df = pd.DataFrame()

        print("\n====================================================")
        print(_PPO["final_message"])
        print("Saved models:")
        for stage in _PPO_STAGES:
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
            show_cols = [c for c in _PPO_REPORTING["show_columns"] if c in summary_df.columns]
            sort_by = _PPO_REPORTING["sort_by"]

            print("\nPPO 10-1 evaluation summary:")
            print(summary_df[show_cols].sort_values(sort_by).to_string(index=False))

        print("\nLast training episodes:")
        tail_n = int(_PPO_REPORTING["tail_training_episodes"])
        if len(all_ep) > 0:
            print(all_ep.tail(tail_n).to_string(index=False))

        elapsed_s = time.monotonic() - run_started_at
        print("\nTotal training script time:", format_elapsed_time(elapsed_s))

if __name__ == "__main__":
    main()
