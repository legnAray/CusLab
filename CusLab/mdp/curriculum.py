from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from CusLab.envs.b2 import B2BaseEnv


def update_terrain_levels(env: "B2BaseEnv", env_ids):
    if not hasattr(env, "terrain_type_indices"):
        terrain_types = env.scene.terrain.terrain_types
        env.terrain_type_indices = {}
        for terrain_type in torch.unique_consecutive(terrain_types):
            mask = terrain_types == terrain_type
            if torch.any(mask):
                env.terrain_type_indices[int(terrain_type.item())] = torch.where(mask)[0]

    distance = torch.norm(
        env.robot.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
        dim=1,
    )
    move_up = distance > env.scene.terrain.cfg.terrain_generator.size[0] / 2
    move_down = (
        distance < torch.norm(env.command_generator.command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    )
    move_down *= ~move_up
    env.scene.terrain.update_env_origins(env_ids, move_up, move_down)

    terrain_levels = env.scene.terrain.terrain_levels.float()
    extras = {"Curriculum/terrain_levels": torch.mean(terrain_levels)}
    for terrain_type, indices in env.terrain_type_indices.items():
        extras[f"Curriculum/terrain_levels/type_{terrain_type}"] = torch.mean(terrain_levels[indices])
    return extras


def update_command_levels(env: "B2BaseEnv", env_ids):
    # not good now
    episode_sums = env.reward_manager._episode_sums["track_lin_vel_xy_exp"]
    reward_term_cfg = env.reward_manager.get_term_cfg("track_lin_vel_xy_exp")
    command_ranges = env.command_generator.cfg.ranges
    delta_range = torch.tensor([-0.05, 0.05], device=env.device)
    if torch.mean(episode_sums[env_ids]) / env.max_episode_length_s > 0.9 * reward_term_cfg.weight:
        lin_vel_x = torch.tensor(command_ranges.lin_vel_x, device=env.device)
        command_ranges.lin_vel_x = tuple(
            torch.clip(
                lin_vel_x + delta_range,
                env.commands_cfg.curriculum_x[0],
                env.commands_cfg.curriculum_x[1],
            ).tolist()
        )
    extras = {"Curriculum/lin_vel_x_max": command_ranges.lin_vel_x[1]}
    return extras
