from typing import TYPE_CHECKING, Sequence

import isaaclab.envs.mdp as mdp
import torch
from isaaclab.devices import Se2Gamepad, Se2GamepadCfg, Se2Keyboard, Se2KeyboardCfg
from isaaclab.envs.mdp import UniformVelocityCommandCfg

if TYPE_CHECKING:
    from CusLab.envs.base_config import CommandsCfg
    from CusLab.envs.g1_base.g1_base_env import G1BaseEnv


class VelocityWithControllerCommand(mdp.commands.UniformVelocityCommand):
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
        self.command_dim = cfg.command_dim
        if self.controller_type == "keyboard":
            self.controller = Se2Keyboard(
                Se2KeyboardCfg(
                    v_x_sensitivity=self.cfg.ranges.lin_vel_x[1],
                    v_y_sensitivity=self.cfg.ranges.lin_vel_y[1],
                    omega_z_sensitivity=self.cfg.ranges.ang_vel_z[1],
                )
            )
        elif self.controller_type == "joystick":
            self.controller = Se2Gamepad(
                Se2GamepadCfg(
                    v_x_sensitivity=self.cfg.ranges.lin_vel_x[1],
                    v_y_sensitivity=self.cfg.ranges.lin_vel_y[1],
                    omega_z_sensitivity=self.cfg.ranges.ang_vel_z[1],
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
            self.vel_command_b[:, :] = self.controller.advance().detach().to(self.device)[: self.command_dim]
        else:
            super()._update_command()
