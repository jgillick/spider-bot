import re
import glob
import math
import torch
import shutil
import pickle
import argparse
from os import path, makedirs
from datetime import datetime
import yaml
import genesis as gs

from genesis_forge.wrappers import (
    VideoWrapper,
    RslRlWrapper,
)
from .environment import SpiderRobotEnv
from rsl_rl.runners import OnPolicyRunner

THIS_DIR = path.dirname(path.abspath(__file__))
DEFAULT_RSL_CONFIG = path.join(THIS_DIR, "ppo.yaml")

# Training parameters
TOTAL_BATCH = 196_608
MIN_STEPS_PER_ENV = 24
TARGET_MINI_BATCH = 24_576


parser = argparse.ArgumentParser(add_help=True)
parser.add_argument("-n", "--num_envs", type=int, default=4048)
parser.add_argument("-i", "--max_iterations", type=int, default=2_000)
parser.add_argument("-d", "--device", type=str, default="gpu")
parser.add_argument("-c", "--config", type=str, default=DEFAULT_RSL_CONFIG)
parser.add_argument(
    "-t", "--terrain", type=str, default="mixed", help="Set terrain: flat, rough, mixed"
)
parser.add_argument(
    "--lidar",
    action="store_true",
    default=False,
    help="Enable the lidar height sensor.",
)
parser.add_argument("-e", "--experiment_name", type=str)
parser.add_argument(
    "--resume",
    action="store_true",
    default=False,
    help="Continue the run named by -e from its latest checkpoint. -i is the number of additional iterations.",
)
args = parser.parse_args()
if args.resume and not args.experiment_name:
    parser.error("--resume requires -e/--experiment_name")


def latest_checkpoint(log_path: str) -> str:
    """
    Find the model_<iteration>.pt file with the highest iteration in the log directory.
    """
    checkpoints = glob.glob(path.join(log_path, "model_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {log_path}")
    return max(checkpoints, key=lambda f: int(re.search(r"model_(\d+)\.pt$", f).group(1)))


def training_cfg(yaml_path: str, exp_name: str, max_iterations: int, num_envs: int, experiment_name: str):
    """
    Load the training configuration from the YAML file.
    """

    # Read the YAML file in rsl_rl/ppo.yaml
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    cfg["runner"]["experiment_name"] = exp_name
    cfg["runner"]["max_iterations"] = max_iterations
    cfg["runner"]["experiment_name"] = experiment_name

    # Adjust parameters based on the number of environments
    # Target training batch size of ~98,304 (98,304 / num parallel envs = num_steps_per_env)
    # Based on: https://arxiv.org/abs/2109.11978
    num_steps_per_env = math.ceil(TOTAL_BATCH / num_envs)
    total_batch = num_envs * num_steps_per_env
    num_mini_batches = round(total_batch / TARGET_MINI_BATCH)
    num_learning_epochs = 6 - round(math.log2(num_envs / 2048))
    cfg["runner"]["num_steps_per_env"] = max(MIN_STEPS_PER_ENV, num_steps_per_env)
    cfg["runner"]["algorithm"]["num_mini_batches"] = max(4, num_mini_batches)
    cfg["runner"]["algorithm"]["num_learning_epochs"] = max(3, num_learning_epochs)

    return cfg["runner"]


def main():
    # Initialize Genesis
    backend = gs.constants.backend.gpu
    if args.device == "cpu":
        backend = gs.constants.backend.cpu
        torch.set_default_device("cpu")

    # Logging directory
    log_base_dir = path.join(THIS_DIR, "logs")
    experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.experiment_name:
        experiment_name = args.experiment_name
    else:
        experiment_name += f"_{args.terrain}"
        if args.lidar:
            experiment_name += "_lidar"
    log_path = path.join(log_base_dir, experiment_name)
    resume_path = None
    if args.resume:
        resume_path = latest_checkpoint(log_path)
    elif path.exists(log_path):
        shutil.rmtree(log_path)
    makedirs(log_path, exist_ok=True)
    print(f"Logging to: {log_path}")

    # Load training configuration
    cfg = training_cfg(args.config, "", args.max_iterations, args.num_envs, experiment_name)
    seed = cfg.get("seed", 1)

    # Save snapshot (a resumed run keeps the snapshot from its original start)
    if not args.resume:
        pickle.dump(
            {"args": args, "seed": seed, "rsl_rl": cfg},
            open(path.join(log_path, "cfgs.pkl"), "wb"),
        )
        makedirs(path.join(log_path, "code"), exist_ok=True)
        shutil.copy(path.join(THIS_DIR, "train.py"), path.join(log_path, "code", "train.py"))
        shutil.copy(path.join(THIS_DIR, "environment.py"), path.join(log_path, "code", "environment.py"))

    # Create environment
    gs.init(logging_level="warning", backend=backend, performance_mode=True, seed=seed)
    env = SpiderRobotEnv(
        num_envs=args.num_envs,
        headless=True,
        terrain=args.terrain,
        height_sensor=args.lidar,
    )

    # Record videos in regular intervals
    env = VideoWrapper(
        env,
        video_length_sec=15,
        out_dir=path.join(log_path, "videos"),
        iteration_trigger=lambda i: i % 100 == 0,
        steps_per_iteration=cfg["num_steps_per_env"],
        wait_for_episode_start=True
    )

    # Build the environment
    env = RslRlWrapper(env)
    env.build()
    env.reset()

    # Train
    print("💪 Training model...")
    runner = OnPolicyRunner(env, cfg, log_path, device=gs.device)
    runner.add_git_repo_to_log('.')
    if resume_path:
        print(f"Resuming from: {resume_path}")
        runner.load(resume_path)
    runner.learn(
        num_learning_iterations=args.max_iterations, init_at_random_ep_len=False
    )
    env.close()


if __name__ == "__main__":
    main()
