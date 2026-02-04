import argparse
import os
import sys

import cusrl
from sympy import false

cusrl.config.enable_flash_attention(False)
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Export a trained agent for inference.")
# fmt: off
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument("--load_run", type=str, required=True, help="Path to the checkpoint directory of a run.")
parser.add_argument("--output_dir", type=str, default="exported", metavar="DIR",
                    help="Directory to save exported files to (default: ./exported)")
parser.add_argument("--dynamo", action="store_true",
                    help="Whether to use PyTorch Dynamo for exporting")
parser.add_argument("--silent", action="store_true",
                    help="Whether to suppress output messages")
AppLauncher.add_app_launcher_args(parser)
# fmt: on

args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True  # Force headless mode for export
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
from CusLab.terrains.terrain_generator_cfg import HARD_MIXED_TERRAINS_CFG


def main():
    from CusLab.envs import task_registry
    from CusLab.envs.adapters.cusrl_adapter import CusrlAdapter

    env_cfg, _, cusrl_cfg = task_registry.get_cfgs(args_cli.task)
    env_cfg.noise.add_noise = False
    env_cfg.scene.terrain_type = "generator"
    env_cfg.scene.terrain_generator = HARD_MIXED_TERRAINS_CFG
    env_cfg.scene.num_envs = 1

    env_class = task_registry.get_task_class(args_cli.task)
    env = env_class(env_cfg, args_cli.headless)
    env.update_spec_for_export()
    env = CusrlAdapter(env)

    agent_factory = cusrl_cfg.agent_factory
    agent = agent_factory.from_environment(env)

    trial = cusrl.Trial(args_cli.load_run)
    checkpoint = trial.load_checkpoint(map_location=agent.device)
    agent.load_state_dict(checkpoint["agent"])
    env.load_state_dict(checkpoint["environment"])

    output_dir = args_cli.output_dir

    agent.export(
        os.path.join(output_dir, trial.name), dynamo=args_cli.dynamo, verbose=not args_cli.silent, optimize=false
    )

    print("\033[0;32mExport completed successfully!\033[0m")
    sys.exit(0)


if __name__ == "__main__":
    main()
    simulation_app.close()
