from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from CusLab.envs.g1 import G1CmgEnv


def reset_joints_RSI(
    env: "G1CmgEnv",
    env_ids: torch.Tensor,
):
    sampled_data = env.rsi_motion.sample(len(env_ids))

    joint_pos_increment_bfs = sampled_data["joint_pos_increment"][:, env.dfs_to_bfs_map]
    joint_pos = joint_pos_increment_bfs + env.robot.data.default_joint_pos[env_ids].clone()

    joint_vel_bfs = sampled_data["joint_vel"][:, env.dfs_to_bfs_map]

    joint_pos_limits = env.robot.data.soft_joint_pos_limits[env_ids]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])

    joint_vel_limits = env.robot.data.soft_joint_vel_limits[env_ids]
    joint_vel = joint_vel_bfs.clamp_(-joint_vel_limits, joint_vel_limits)

    env.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
