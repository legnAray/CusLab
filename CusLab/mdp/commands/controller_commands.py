from typing import TYPE_CHECKING, Sequence

import isaaclab.envs.mdp as mdp
import numpy as np
import torch
from isaaclab.devices import Se2Keyboard
from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg

from CusLab.device import Se2VelGamepad, Se2VelGamepadCfg, Se3MixedGamepad, Se3MixedGamepadCfg

from .velocity_pose_command import (
    VelocityPoseCommand,
    VelocityPoseCommandCfg,
    VelocityPoseCommandwithStopSignal,
    VelocityPoseCommandwithStopSignalCfg,
)

if TYPE_CHECKING:
    from CusLab.envs.base_config import CommandsCfg


def _to_device_tensor(command: torch.Tensor | np.ndarray, device: torch.device) -> torch.Tensor:
    if isinstance(command, torch.Tensor):
        return command.to(device)
    return torch.as_tensor(command, dtype=torch.float32, device=device)


class Se2VelWithControllerCommand(UniformVelocityCommand):
    cfg: "CommandsCfg"

    def __init__(self, cfg: "CommandsCfg", env):
        isaac_cfg: UniformVelocityCommandCfg = UniformVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=cfg.resampling_time_range,
            rel_standing_envs=cfg.rel_standing_envs,
            rel_heading_envs=cfg.rel_heading_envs,
            heading_command=cfg.heading_command,
            heading_control_stiffness=cfg.heading_control_stiffness,
            debug_vis=cfg.debug_vis,
            ranges=cfg.ranges,
        )
        super().__init__(isaac_cfg, env)
        self.controller_type = cfg.controller_type
        if self.controller_type == "keyboard":
            self.controller = Se2Keyboard(
                v_x_sensitivity=self.cfg.ranges.lin_vel_x[1],
                v_y_sensitivity=self.cfg.ranges.lin_vel_y[1],
                omega_z_sensitivity=self.cfg.ranges.ang_vel_z[1],
            )
        elif self.controller_type == "joystick":
            self.controller = Se2VelGamepad(
                Se2VelGamepadCfg(
                    v_x_range=self.cfg.ranges.lin_vel_x,
                    v_y_range=self.cfg.ranges.lin_vel_y,
                    omega_z_range=self.cfg.ranges.ang_vel_z,
                    dead_zone=0.01,
                )
            )
        else:
            self.controller = None

    def _resample_command(self, env_ids: Sequence[int]):
        if self.controller_type is None:
            super()._resample_command(env_ids)

    def _update_command(self):
        if self.controller_type == "keyboard" or self.controller_type == "joystick":
            command = _to_device_tensor(self.controller.advance(), self.device)
            self.vel_command_b[:, :] = command
            self.is_standing_env.fill_(False)
        else:
            super()._update_command()


class Se3MixedWithControllerCommand(VelocityPoseCommand):
    cfg: "CommandsCfg"

    def __init__(self, cfg: "CommandsCfg", env):
        isaac_cfg = VelocityPoseCommandCfg(
            asset_name="robot",
            resampling_time_range=cfg.resampling_time_range,
            rel_standing_envs=cfg.rel_standing_envs,
            debug_vis=cfg.debug_vis,
            rel_heading_envs=cfg.rel_heading_envs,
            heading_command=cfg.heading_command,
            heading_control_stiffness=cfg.heading_control_stiffness,
            ranges=cfg.ranges,
        )
        super().__init__(isaac_cfg, env)
        self.controller_type = cfg.controller_type
        if self.controller_type == "joystick":
            self.controller = Se3MixedGamepad(
                Se3MixedGamepadCfg(
                    v_x_range=self.cfg.ranges.lin_vel_x,
                    v_y_range=self.cfg.ranges.lin_vel_y,
                    omega_z_range=self.cfg.ranges.ang_vel_z,
                    height_range=self.cfg.ranges.base_height,
                    pitch_range=self.cfg.ranges.ang_pitch,
                    roll_range=self.cfg.ranges.ang_roll,
                    dead_zone=0.01,
                )
            )
        else:
            self.controller = None

    def _resample_command(self, env_ids: Sequence[int]):
        if self.controller_type is None:
            super()._resample_command(env_ids)

    def _update_command(self):
        if self.controller_type == "joystick":
            command = _to_device_tensor(self.controller.advance(), self.device)  # x y yaw pitch z roll
            command[[3, 4]] = command[[4, 3]]  # x y yaw z pitch roll
            command[1] = -command[1]
            self.vel_command_b[:, :] = command[:3]
            self.pose_command[:, :] = command[3:]
            self.is_standing_env.fill_(False)
        else:
            super()._update_command()


class Se3MixedWithControllerCommandwithStopSignal(VelocityPoseCommandwithStopSignal):
    cfg: "CommandsCfg"

    def __init__(self, cfg: "CommandsCfg", env):
        isaac_cfg = VelocityPoseCommandwithStopSignalCfg(
            asset_name="robot",
            resampling_time_range=cfg.resampling_time_range,
            rel_standing_envs=cfg.rel_standing_envs,
            debug_vis=cfg.debug_vis,
            rel_heading_envs=cfg.rel_heading_envs,
            heading_command=cfg.heading_command,
            heading_control_stiffness=cfg.heading_control_stiffness,
            ranges=cfg.ranges,
        )
        super().__init__(isaac_cfg, env)
        self.controller_type = cfg.controller_type
        if self.controller_type == "joystick":
            self.controller = Se3MixedGamepad(
                Se3MixedGamepadCfg(
                    v_x_range=self.cfg.ranges.lin_vel_x,
                    v_y_range=self.cfg.ranges.lin_vel_y,
                    omega_z_range=self.cfg.ranges.ang_vel_z,
                    height_range=self.cfg.ranges.base_height,
                    pitch_range=self.cfg.ranges.ang_pitch,
                    roll_range=self.cfg.ranges.ang_roll,
                    dead_zone=0.01,
                )
            )
        else:
            self.controller = None

    def _resample_command(self, env_ids: Sequence[int]):
        if self.controller_type is None:
            super()._resample_command(env_ids)

    def _update_command(self):
        if self.controller_type == "joystick":
            command = _to_device_tensor(self.controller.advance(), self.device)  # x y yaw pitch z roll
            command[[3, 4]] = command[[4, 3]]  # x y yaw z pitch roll
            command[1] = -command[1]
            self.vel_command_b[:, :] = command[:3]
            self.pose_command[:, :] = command[3:]
            self.is_standing_env.fill_(False)
            self.is_stop_signal_env.fill_(False)
        else:
            super()._update_command()
