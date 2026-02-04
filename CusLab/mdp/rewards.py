from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from CusLab.envs import B2BaseEnv, B2HeightmapEnv, G1BaseEnv

"""
tracking rewards:

- `track_lin_vel_xy_yaw_frame_exp`:
    Matches commanded XY base speed in the yaw-aligned frame.

- `track_ang_vel_z_world_exp`:
    Aligns the robot's world-frame yaw rate with the commanded yaw rate.

- `track_base_height`:
    Keeps the base height close to the commanded height (plus terrain elevation).

- `track_base_pitch`:
    Drives torso pitch toward the commanded pitch after compensating for terrain pitch.

- `track_base_roll`:
    Tracks the commanded torso roll relative to terrain roll.

- `track_lin_vel_xy_avg`:
    Uses a sliding-window average of linear velocity to reward low-frequency tracking of the commanded velocity.
"""


# in experience, std around 0.55*max_vel works well
def track_lin_vel_xy_yaw_frame_exp(env: "B2BaseEnv", std: float) -> torch.Tensor:
    vel_yaw = math_utils.quat_rotate_inverse(
        math_utils.yaw_quat(env.robot.data.root_quat_w), env.robot.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.sum(torch.square(env.command_generator.command[:, :2] - vel_yaw[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(env: "B2BaseEnv", std: float) -> torch.Tensor:
    ang_vel_error = torch.square(env.command_generator.command[:, 2] - env.robot.data.root_ang_vel_w[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def track_base_height(env: "B2HeightmapEnv", std: float) -> torch.Tensor:
    base_height = env.robot.data.root_link_pos_w[:, 2]
    height_error = torch.square(env.command_generator.command[:, 3] - base_height + env.root_terrain_height)
    return torch.exp(-height_error / std**2)


def track_base_pitch(env: "B2HeightmapEnv", std: float) -> torch.Tensor:
    _, pitch, _ = math_utils.euler_xyz_from_quat(env.robot.data.root_quat_w)
    pitch_error = torch.square(env.command_generator.command[:, 4] - pitch + env.terrain_pitch)
    return torch.exp(-pitch_error / std**2)


def track_base_roll(env: "B2HeightmapEnv", std: float) -> torch.Tensor:
    roll, _, _ = math_utils.euler_xyz_from_quat(env.robot.data.root_quat_w)
    roll_error = torch.square(env.command_generator.command[:, 5] - roll + env.terrain_roll)
    return torch.exp(-roll_error / std**2)

"""
regularization penalties:

- `is_terminated`:
    penalizes dead environments.

- `is_alive`:
    rewards alive environments.

- `action_limits`:
    penalizes large action magnitudes to keep torques within reasonable limits.

- `action_rate_l2`:
    penalizes rapid changes in consecutive actions to encourage smooth control.

- `action_smoothness_l2`:
    penalizes second-order differences in actions to reduce jerk and improve smoothness.

- `joint_deviation_l1`:
    penalizes joint positions deviating from their default pose.

- `joint_deviation_l1_spec`:
    penalizes joint positions exceeding specified limits.

- `energy`:
    penalizes excessive energy usage based on torque and joint velocity.

- `body_orientation_l2`:
    penalizes body orientation deviation from the gravity-aligned upright pose.

- `undesired_contacts`:
    penalizes contacts on body parts that should not touch the environment.

- `feet_air_time`:
    rewards sufficient air time during swing phase when moving.

- `feet_air_time_positive_biped`:
    rewards proper single-stance or swing-phase timing for biped locomotion.

- `fly`:
    detects near-zero contact to identify airborne states (e.g., jumping or unintended lift-off).

- `feet_slide`:
    penalizes foot sliding while in contact with the ground.

- `contact_force`:
    penalizes overly large contact forces on specified bodies.

- `feet_stumble`:
    penalizes stumbling events detected by abnormal horizontal vs vertical contact forces.

- `feet_too_near_humanoid`:
    penalizes feet being too close, encouraging stable step width.

- `feet_y_distance`:
    penalizes deviation of lateral foot spacing from a desired value.

- `stand_still_without_cmd`:
    penalizes posture deviation when no command is given, encouraging stable idle stance.

- `contact_stand_still_without_velocity_cmd`:
    rewards stable multi-foot contact when velocity command is near zero.
"""


def is_terminated(env: "B2BaseEnv") -> torch.Tensor:
    # return env.reset_buf * ~env.time_out_buf
    return env.terminated_buf  # equal to above


def is_alive(env: "B2BaseEnv") -> torch.Tensor:
    return ~env.terminated_buf


def action_limits(env: "G1BaseEnv") -> torch.Tensor:
    return torch.sum(torch.square(env.action), dim=1)


def action_rate_l2(env: "B2BaseEnv") -> torch.Tensor:
    return torch.sum(
        torch.square(
            env.action_buffer._circular_buffer.buffer[:, -1, :] - env.action_buffer._circular_buffer.buffer[:, -2, :]
        ),
        dim=1,
    )


def action_smoothness_l2(env: "B2BaseEnv") -> torch.Tensor:
    return torch.sum(
        torch.square(
            env.action_buffer._circular_buffer.buffer[:, -1, :]
            - 2 * env.action_buffer._circular_buffer.buffer[:, -2, :]
            + env.action_buffer._circular_buffer.buffer[:, -3, :]
        ),
        dim=-1,
    )


def joint_deviation_l1(env: "B2BaseEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    angle = robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(angle), dim=1)


def joint_deviation_l1_spec(
    env: "G1BaseEnv",
    asset_cfg: SceneEntityCfg,
    limit: float | list[float] | tuple[float, ...] | torch.Tensor = 0.3,
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    joint_pos = robot.data.joint_pos[:, asset_cfg.joint_ids]
    limit_tensor = torch.as_tensor(limit, dtype=joint_pos.dtype, device=joint_pos.device)
    if limit_tensor.ndim > 0 and limit_tensor.shape[0] != len(asset_cfg.joint_ids):
        raise ValueError(
            f"Limit tensor shape {limit_tensor.shape} does not match joint_ids length {len(asset_cfg.joint_ids)}."
        )
    deviation = joint_pos - limit_tensor
    return torch.sum(torch.abs(deviation), dim=1)


def energy(env: "B2BaseEnv", k: float = 0.2) -> torch.Tensor:
    reward = torch.sum(
        torch.relu(
            k * torch.square(env.robot.data.applied_torque) + env.robot.data.applied_torque * env.robot.data.joint_vel
        ),
        dim=-1,
    )
    return reward


def body_orientation_l2(env: "B2BaseEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    body_orientation = math_utils.quat_rotate_inverse(
        robot.data.body_quat_w[:, asset_cfg.body_ids[0], :], robot.data.GRAVITY_VEC_W
    )
    return torch.sum(torch.square(body_orientation[:, :2]), dim=1)


def undesired_contacts(
    env: "B2BaseEnv",
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=1)


def feet_air_time(
    env: "B2BaseEnv",
    sensor_cfg: SceneEntityCfg,
    threshold: float,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    reward *= torch.norm(env.command_generator.command[:, :2], dim=1) > 0.1
    return reward


def feet_air_time_positive_biped(
    env: "G1BaseEnv",
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clip(reward, max=threshold)
    # no reward for zero command
    reward *= (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) > 0.1
    return reward


def foot_clearance(
    env: "B2HeightmapEnv", asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: Articulation = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(
        asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - env.feet_terrain_height - target_height
    )
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)


def fly(
    env: "B2BaseEnv",
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=-1) < 0.5


def feet_slide(
    env: "B2BaseEnv",
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    robot: Articulation = env.scene[asset_cfg.name]
    body_vel = robot.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def contact_force(
    env: "B2BaseEnv",
    sensor_cfg: SceneEntityCfg,
    threshold: float = 450,
    max_reward: float = 400,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    reward = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].norm(dim=-1)
    reward[reward < threshold] = 0
    reward[reward > threshold] -= threshold
    reward = reward.clamp(min=0, max=max_reward)
    return reward


def feet_stumble(env: "G1BaseEnv", sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return torch.any(
        torch.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
        > 5 * torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]),
        dim=1,
    )


def feet_too_near_humanoid(
    env: "G1BaseEnv",
    asset_cfg: SceneEntityCfg,
    threshold: float = 0.2,
) -> torch.Tensor:
    assert len(asset_cfg.body_ids) == 2
    robot: Articulation = env.scene[asset_cfg.name]
    feet_pos = robot.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


def feet_y_distance(env: "G1BaseEnv") -> torch.Tensor:
    leftfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[0], :] - env.robot.data.root_link_pos_w[:, :]
    rightfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[1], :] - env.robot.data.root_link_pos_w[:, :]
    leftfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(env.robot.data.root_link_quat_w[:, :]), leftfoot)
    rightfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(env.robot.data.root_link_quat_w[:, :]), rightfoot)
    y_distance_b = torch.abs(leftfoot_b[:, 1] - rightfoot_b[:, 1] - 0.25)
    y_vel_flag = torch.abs(env.command_generator.command[:, 1]) < 0.1
    return y_distance_b * y_vel_flag


def stand_still_without_cmd(
    env: "G1BaseEnv",
    asset_cfg: SceneEntityCfg,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    diff_angle = robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    reward = torch.sum(torch.abs(diff_angle), dim=1)
    cmd = env.command_generator.command.clone()
    cmd[:, 2] *= 10
    reward *= torch.norm(cmd[:, :], dim=1) < command_threshold
    return reward


def contact_stand_still_without_velocity_cmd(
    env: "B2HeightmapEnv",
    scene_cfg: SceneEntityCfg,
    contact_min_threshold: float = 50.0,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[scene_cfg.name]
    net_forces = contact_sensor.data.net_forces_w[:, scene_cfg.body_ids, 2]
    is_stop = env.command_generator.is_stop_signal_env
    all_feet_contact = torch.all(net_forces > contact_min_threshold, dim=1).float()
    reward = torch.where(is_stop, all_feet_contact, 0.0)
    return reward


def trot_gait_contact(
    env: "B2HeightmapEnv",
    sensor_cfg: SceneEntityCfg,
    contact_min_threshold: float = 10.0,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    contacts = net_forces > contact_min_threshold
    # Uses the provided foot order (e.g., FR, FL, RR, RL) and compares to trot patterns 1001 and 0110.
    target_patterns = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]], device=contacts.device, dtype=torch.bool)
    mismatches = (contacts.unsqueeze(1) != target_patterns.unsqueeze(0)).sum(dim=-1)
    min_mismatches = torch.min(mismatches, dim=1)[0]
    reward = 1.0 - min_mismatches.float() / 2.0
    return torch.clamp(reward, min=0.0)


def bound_gait_contact(
    env: "B2HeightmapEnv",
    sensor_cfg: SceneEntityCfg,
    contact_min_threshold: float = 10.0,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    contacts = net_forces > contact_min_threshold
    # Uses the provided foot order (e.g., FR, FL, RR, RL) and compares to trot patterns 1001 and 0110.
    target_patterns = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]], device=contacts.device, dtype=torch.bool)
    mismatches = (contacts.unsqueeze(1) != target_patterns.unsqueeze(0)).sum(dim=-1)
    min_mismatches = torch.min(mismatches, dim=1)[0]
    reward = 1.0 - min_mismatches.float() / 2.0
    return torch.clamp(reward, min=0.0)


def pace_gait_contact(
    env: "B2HeightmapEnv",
    sensor_cfg: SceneEntityCfg,
    contact_min_threshold: float = 10.0,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    contacts = net_forces > contact_min_threshold
    # Uses the provided foot order (e.g., FR, FL, RR, RL) and compares to trot patterns 1001 and 0110.
    target_patterns = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]], device=contacts.device, dtype=torch.bool)
    mismatches = (contacts.unsqueeze(1) != target_patterns.unsqueeze(0)).sum(dim=-1)
    min_mismatches = torch.min(mismatches, dim=1)[0]
    reward = 1.0 - min_mismatches.float() / 2.0
    return torch.clamp(reward, min=0.0)


def pronk_gait_contact(
    env: "B2HeightmapEnv",
    sensor_cfg: SceneEntityCfg,
    contact_min_threshold: float = 10.0,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    contacts = net_forces > contact_min_threshold
    # Uses the provided foot order (e.g., FR, FL, RR, RL) and compares to trot patterns 1001 and 0110.
    target_patterns = torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0]], device=contacts.device, dtype=torch.bool)
    mismatches = (contacts.unsqueeze(1) != target_patterns.unsqueeze(0)).sum(dim=-1)
    min_mismatches = torch.min(mismatches, dim=1)[0]
    reward = 1.0 - min_mismatches.float() / 2.0
    return torch.clamp(reward, min=0.0)
