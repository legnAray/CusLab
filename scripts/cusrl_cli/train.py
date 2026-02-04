import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train an RL agent with cusrl.")

parser.add_argument("--seed", type=int, default=42, help="Seed used for the environment")
parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False)
parser.add_argument("--env", default="direct", choices=["isaaclab", "direct"], help="direct or isaaclab")
parser.add_argument("--task", type=str, default=None, required=True, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--run_name", type=str, default="CusLab", help="Name of this run.")
parser.add_argument(
    "--logger",
    type=str,
    default="tensorboard",
    choices=["tensorboard", "wandb"],
    help="Logger module to use.",
)
parser.add_argument("--log_dir", type=str, default="logs/cusrl")
parser.add_argument("--log_interval", type=int, default=1)
parser.add_argument("--num_iterations", type=int, default=200000, help="RL Policy training iterations.")
parser.add_argument("--init_iteration", type=int)
parser.add_argument(
    "--save_interval",
    type=int,
    default=500,
    help="Interval to save the model checkpoint.",
)
parser.add_argument("--checkpoint", type=str)

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

import os
import sys

import torch

local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(local_rank)
args_cli.device = f"cuda:{local_rank}"

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

import cusrl

if args_cli.env == "direct":
    from CusLab.envs import *
    from CusLab.envs.adapters.cusrl_adapter import CusrlAdapter
    from CusLab.utils import task_registry
else:
    from isaaclab.envs import DirectRLEnv
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry


def main():
    cusrl.set_global_seed(args_cli.seed, deterministic=args_cli.deterministic)

    if args_cli.env == "direct":
        env_class_name = args_cli.task
        env_class = task_registry.get_task_class(env_class_name)
        env_cfg, _, cusrl_cfg = task_registry.get_cfgs(env_class_name)
        if args_cli.num_envs is not None:
            env_cfg.scene.num_envs = args_cli.num_envs

        env = env_class(env_cfg, args_cli.headless)
        env = CusrlAdapter(env)

        print("\033[0m")  # Reset color for terminal output

        cusrl.Trainer(
            env,
            cusrl_cfg.agent_factory,
            logger_factory=cusrl.make_logger_factory(
                args_cli.logger,
                log_dir=f"{args_cli.log_dir}/{env_class_name}",
                name=args_cli.run_name,
                interval=args_cli.log_interval,
            ),
            num_iterations=args_cli.num_iterations,
            init_iteration=args_cli.init_iteration,
            save_interval=args_cli.save_interval,
            checkpoint_path=args_cli.checkpoint,
        ).run_training_loop()

        print("[INFO] Playing finished.")
        sys.exit(0)
    else:
        env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
        DirectRLEnv.seed(args_cli.seed)
        env = cusrl.environment.isaaclab.make_isaaclab_env(args_cli.task, cfg=env_cfg, disable_env_checker=True)
        raise NotImplementedError("Trainer is not implemented for isaaclab envs yet.")
    # agent_factory.dtype = torch.bfloat16


if __name__ == "__main__":
    main()
    simulation_app.close()
