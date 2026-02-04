from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, FRAME_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class VelocityPoseCommand(CommandTerm):
    r"""Command generator that combines velocity and pose commands.

    This command generator extends the functionality of UniformVelocityCommand by adding pose control.
    It includes all velocity command features:
    - Linear velocity in x and y direction (in robot base frame)
    - Angular velocity around z-axis (yaw, in robot base frame)
    - Heading command support with proportional control
    - Standing environments support
    - Heading vs direct angular velocity control

    Plus additional pose control:
    - Base height (z position)
    - Pitch and roll angles for base orientation

    The command format is [vel_x, vel_y, vel_yaw, base_height, ang_pitch, ang_roll].
    """

    cfg: "VelocityPoseCommandCfg"
    """The configuration of the command generator."""

    def __init__(self, cfg: "VelocityPoseCommandCfg", env: "ManagerBasedRLEnv"):
        """Initialize the command generator.

        Args:
            cfg: The configuration of the command generator.
            env: The environment.
        """
        # initialize the base class
        super().__init__(cfg, env)

        # check configuration (same as UniformVelocityCommand)
        if self.cfg.heading_command and self.cfg.ranges.heading is None:
            raise ValueError(
                "The velocity command has heading commands active (heading_command=True) but the `ranges.heading`"
                " parameter is set to None."
            )
        if self.cfg.ranges.heading and not self.cfg.heading_command:
            import omni.log

            omni.log.warn(
                f"The velocity command has the 'ranges.heading' attribute set to '{self.cfg.ranges.heading}'"
                " but the heading command is not active. Consider setting the flag for the heading command to True."
            )

        # obtain the robot asset
        self.robot: Articulation = env.scene[cfg.asset_name]

        self.robot_height_max = cfg.ranges.base_height[1]

        # create buffers to store the command
        # -- velocity command: x vel, y vel, yaw vel, heading (same as UniformVelocityCommand)
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_target = torch.zeros(self.num_envs, device=self.device)
        self.is_heading_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # -- pose command: base_height, ang_pitch, ang_roll
        self.pose_command = torch.zeros(self.num_envs, 3, device=self.device)

        # -- combined command: [vel_x, vel_y, vel_yaw, base_height, ang_pitch, ang_roll]
        self.velocity_pose_command = torch.zeros(self.num_envs, 6, device=self.device)

        # -- metrics for tracking performance
        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_base_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_ang_pitch"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_ang_roll"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        """Return a string representation of the command generator."""
        msg = "VelocityPoseCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        msg += f"\tHeading command: {self.cfg.heading_command}\n"
        if self.cfg.heading_command:
            msg += f"\tHeading probability: {self.cfg.rel_heading_envs}\n"
        msg += f"\tStanding probability: {self.cfg.rel_standing_envs}"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired velocity and pose command. Shape is (num_envs, 6).

        Format: [vel_x, vel_y, vel_yaw, base_height, ang_pitch, ang_roll]
        """
        # Update combined command from velocity and pose components
        self.velocity_pose_command[:, :3] = self.vel_command_b
        self.velocity_pose_command[:, 3:] = self.pose_command
        return self.velocity_pose_command

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        """Update the metrics for the command."""
        return

    def _resample_command(self, env_ids: Sequence[int]):
        """Resample the velocity and pose commands for the given environment indices."""
        r = torch.empty(len(env_ids), device=self.device)

        # Sample velocity commands
        self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
        self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
        self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)

        # heading target (if heading command is enabled)
        if self.cfg.heading_command and self.cfg.ranges.heading is not None:
            self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
            # update heading envs
            self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs

        # Sample pose commands
        self.pose_command[env_ids, 0] = r.uniform_(*self.cfg.ranges.base_height)
        self.pose_command[env_ids, 1] = r.uniform_(*self.cfg.ranges.ang_pitch)
        self.pose_command[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_roll)

        # Update standing environments
        self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

    def _update_command(self):
        """Post-processes the velocity and pose command.

        This function replicates UniformVelocityCommand logic for velocity control
        and keeps pose commands intact.
        """
        # Compute angular velocity from heading direction (same as UniformVelocityCommand)
        if self.cfg.heading_command:
            # resolve indices of heading envs
            env_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
            # compute angular velocity
            heading_error = math_utils.wrap_to_pi(self.heading_target[env_ids] - self.robot.data.heading_w[env_ids])
            self.vel_command_b[env_ids, 2] = torch.clip(
                self.cfg.heading_control_stiffness * heading_error,
                min=self.cfg.ranges.ang_vel_z[0],
                max=self.cfg.ranges.ang_vel_z[1],
            )

        # Enforce standing (i.e., zero velocity command) for standing envs
        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
        # Only set velocity commands to zero, keep pose commands intact
        self.vel_command_b[standing_env_ids, :] = 0.0

        # For non-standing (moving) envs, zero out roll in pose command
        moving_env_ids = (~self.is_standing_env).nonzero(as_tuple=False).flatten()
        self.pose_command[moving_env_ids, 2:] = 0.0

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Set the debug visualization for the command."""
        # set visibility of markers
        if debug_vis:
            # create markers if necessary for the first time
            if not hasattr(self, "goal_vel_visualizer"):
                # -- velocity goal
                self.goal_vel_visualizer = VisualizationMarkers(self.cfg.goal_vel_visualizer_cfg)
                # -- current velocity
                self.current_vel_visualizer = VisualizationMarkers(self.cfg.current_vel_visualizer_cfg)
                # -- pose goal
                self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
            # set their visibility to true
            self.goal_vel_visualizer.set_visibility(True)
            self.current_vel_visualizer.set_visibility(True)
            self.goal_pose_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer.set_visibility(False)
                self.current_vel_visualizer.set_visibility(False)
                self.goal_pose_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        """Callback for debug visualization."""
        # check if robot is initialized
        if not self.robot.is_initialized:
            return

        # get marker location
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.4  # lift visualization above robot

        # visualize velocity commands
        vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_xy_velocity_to_arrow(self.vel_command_b[:, :2])
        vel_arrow_scale, vel_arrow_quat = self._resolve_xy_velocity_to_arrow(self.robot.data.root_lin_vel_b[:, :2])

        self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
        self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)

        target_pos = base_pos_w
        base_pos_w[:, 2] += self.pose_command[:, 0] - self.robot_height_max

        _, _, current_yaw = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w)
        target_quat = math_utils.quat_from_euler_xyz(
            self.pose_command[:, 2], self.pose_command[:, 1], current_yaw  # ang_roll  # ang_pitch  # keep current yaw
        )

        self.goal_pose_visualizer.visualize(target_pos, target_quat)

    """
    Internal helpers.
    """

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Converts the XY base velocity command to arrow direction rotation."""
        # use default scale from configuration
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        # arrow-scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(xy_velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(xy_velocity, dim=1) * 3.0
        # arrow-direction
        heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        # convert everything back from base to world frame
        base_quat_w = self.robot.data.root_quat_w
        arrow_quat = math_utils.quat_mul(base_quat_w, arrow_quat)

        return arrow_scale, arrow_quat


class VelocityPoseCommandwithStopSignal(VelocityPoseCommand):
    r"""Command generator that appends a stop indicator to the velocity and pose command.

    This behaves the same as :class:`VelocityPoseCommand` but extends the output format to include a final stop flag.
    The stop flag is ``1`` for half of the environments marked as standing (``is_standing_env``) and ``0`` otherwise.
    The command format is [vel_x, vel_y, vel_yaw, base_height, ang_pitch, ang_roll, stop_flag].
    """

    cfg: "VelocityPoseCommandwithStopSignalCfg"
    """The configuration of the command generator."""

    def __init__(self, cfg: "VelocityPoseCommandwithStopSignalCfg", env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        # combined command with stop flag appended
        self.velocity_pose_command_with_stop = torch.zeros(self.num_envs, 7, device=self.device)
        # track which standing envs should have stop signal
        self.is_stop_signal_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        """Resample commands and determine which standing envs get stop signal."""
        super()._resample_command(env_ids)

        # Among standing envs, only half get the stop signal
        standing_mask = self.is_standing_env[env_ids]
        standing_ids = env_ids[standing_mask.nonzero(as_tuple=False).flatten()]

        if len(standing_ids) > 0:
            r = torch.empty(len(standing_ids), device=self.device)
            self.is_stop_signal_env[standing_ids] = r.uniform_(0.0, 1.0) <= 0.5

    @property
    def command(self) -> torch.Tensor:
        """Return the command with an appended stop flag."""
        base_command = super().command
        self.velocity_pose_command_with_stop[:, :-1] = base_command
        self.velocity_pose_command_with_stop[:, -1] = self.is_stop_signal_env.float()
        return self.velocity_pose_command_with_stop


@configclass
class VelocityPoseCommandCfg(CommandTermCfg):
    """Configuration for the combined velocity and pose command generator.

    This extends UniformVelocityCommand functionality with pose control capabilities.
    """

    class_type: type = VelocityPoseCommand

    asset_name: str = MISSING
    """Name of the asset in the environment for which the commands are generated."""

    heading_command: bool = False
    """Whether to use heading command or angular velocity command. Defaults to False.

    If True, the angular velocity command is computed from the heading error, where the
    target heading is sampled uniformly from provided range. Otherwise, the angular velocity
    command is sampled uniformly from provided range.
    """

    heading_control_stiffness: float = 1.0
    """Scale factor to convert the heading error to angular velocity command. Defaults to 1.0."""

    rel_standing_envs: float = 0.0
    """The sampled probability of environments that should be standing still. Defaults to 0.0."""

    rel_heading_envs: float = 1.0
    """The sampled probability of environments where the robots follow the heading-based angular velocity command
    (the others follow the sampled angular velocity command). Defaults to 1.0.

    This parameter is only used if :attr:`heading_command` is True.
    """

    @configclass
    class Ranges:
        """Uniform distribution ranges for the velocity and pose commands."""

        lin_vel_x: tuple[float, float] = MISSING
        """Range for the linear-x velocity command (in m/s)."""

        lin_vel_y: tuple[float, float] = MISSING
        """Range for the linear-y velocity command (in m/s)."""

        ang_vel_z: tuple[float, float] = MISSING
        """Range for the angular-z velocity command (in rad/s)."""

        heading: tuple[float, float] | None = None
        """Range for the heading command (in rad). Defaults to None.

        This parameter is only used if :attr:`~VelocityPoseCommandCfg.heading_command` is True.
        """

        base_height: tuple[float, float] = MISSING
        """Range for the z position (height) command (in m)."""

        ang_pitch: tuple[float, float] = MISSING
        """Range for the pitch angle command (in rad)."""

        ang_roll: tuple[float, float] = MISSING
        """Range for the roll angle command (in rad)."""

    ranges: Ranges = MISSING
    """Distribution ranges for the velocity and pose commands."""

    goal_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_pose_goal_vel"
    )
    """The configuration for the goal velocity visualization marker. Defaults to GREEN_ARROW_X_MARKER_CFG."""

    current_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_pose_current_vel"
    )
    """The configuration for the current velocity visualization marker. Defaults to BLUE_ARROW_X_MARKER_CFG."""

    goal_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_pose_goal_pose"
    )
    """The configuration for the goal pose visualization marker. Defaults to FRAME_MARKER_CFG."""

    # Set the scale of the visualization markers
    goal_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
    current_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
    goal_pose_visualizer_cfg.markers["frame"].scale = (0.25, 0.25, 0.25)


@configclass
class VelocityPoseCommandwithStopSignalCfg(VelocityPoseCommandCfg):
    """Configuration for :class:`VelocityPoseCommandwithStopSignal`."""

    class_type: type = VelocityPoseCommandwithStopSignal
