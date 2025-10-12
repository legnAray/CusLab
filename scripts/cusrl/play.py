import argparse
import os

import cusrl
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train an RL agent with cusrl.")

parser.add_argument("--env", default="direct", choices=["isaaclab", "direct"], help="direct or isaaclab")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=42, help="Seed used for the environment")
parser.add_argument("--log_dir", type=str, default="logs/cusrl")
parser.add_argument("--load_run", type=str, default=None, help="Run to load from.")
parser.add_argument(
    "--pub",
    action="store_true",
    default=False,
    help="Enable PlotJuggler for visualization.",
)
parser.add_argument(
    "--debug",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Enable debug mode.",
)
parser.add_argument(
    "--controller",
    default="None",
    choices=["keyboard", "joystick", "None", "generator"],
    help="Controller type to use.",
)

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

cusrl.set_global_seed(args_cli.seed)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True
# torch.backends.cudnn.deterministic = False
# torch.backends.cudnn.benchmark = False

if args_cli.env == "direct":
    from CusLab.envs import *
    from CusLab.envs.adapters.cusrl_adapter import CusrlAdapter
    from CusLab.utils import task_registry
else:
    from isaaclab.envs import DirectRLEnv
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry


def main():
    global pj_socket, pj_context  # Declare upfront

    if args_cli.env == "direct":
        env_class_name = args_cli.task
        env_cfg, _, cusrl_cfg = task_registry.get_cfgs(env_class_name)
        env_class = task_registry.get_task_class(env_class_name)
        if args_cli.num_envs is not None:
            env_cfg.scene.num_envs = args_cli.num_envs
        if args_cli.pub:
            env_cfg.publisher.enable = True
    else:
        env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
        DirectRLEnv.seed(args_cli.seed)

    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.events.push_robot = None
    env_cfg.domain_rand.events.random_pd_gains = None
    env_cfg.domain_rand.events.randomize_joint_params = None
    # env_cfg.domain_rand.events.base_com = None
    env_cfg.scene.max_episode_length_s = 300.0
    env_cfg.scene.num_envs = 50 if args_cli.num_envs is None else args_cli.num_envs
    env_cfg.scene.env_spacing = 2.5
    # env_cfg.commands.ranges.pos_x = (-3.0, 3.0)
    # env_cfg.commands.ranges.pos_y = (-3.0, 3.0)
    # env_cfg.commands.ranges.heading = (0.0, 0.0)
    env_cfg.scene.height_scanner.drift_range = (0.0, 0.0)
    # env_cfg.scene.height_scanner.debug_vis = True
    env_cfg.commands.controller_type = args_cli.controller if args_cli.controller != "None" else None
    if env_cfg.scene.terrain_generator is not None:
        env_cfg.scene.terrain_generator.num_rows = 5
        env_cfg.scene.terrain_generator.num_cols = 5
        env_cfg.scene.terrain_generator.curriculum = False
        env_cfg.scene.terrain_generator.difficulty_range = (0.4, 0.4)

    if args_cli.env == "direct":
        if args_cli.num_envs is not None:
            env_cfg.scene.num_envs = args_cli.num_envs
        env = env_class(env_cfg, args_cli.headless)
        env = CusrlAdapter(env)
    else:
        env = cusrl.environment.isaaclab.make_isaaclab_env(args_cli.task, cfg=env_cfg, disable_env_checker=True)

    if args_cli.load_run is None:
        log_root_path = os.path.join(f"{args_cli.log_dir}/{env_class_name}")
        log_root_path = os.path.abspath(log_root_path)
        log_list = os.listdir(log_root_path)
        if len(log_list) == 0:
            print("[ERROR] No logs found in the specified directory.")
            return
        log_list.sort()
        log_root_path = os.path.join(log_root_path, log_list[-1])
    else:
        log_root_path = os.path.join(f"{args_cli.load_run}")
    print(f"[INFO] Loading experiment from directory: {log_root_path}")

    # agent_factory.dtype = torch.bfloat16

    print("\033[0m")
    print(log_root_path)

    cusrl.Player(
        environment=env,
        agent=cusrl_cfg.agent_factory,
        checkpoint_path=log_root_path,
        num_steps=int(1e10),
        timestep=env.spec.timestep,
        deterministic=True,
        verbose=True,
    ).run_playing_loop()


if __name__ == "__main__":
    main()
    simulation_app.close()
