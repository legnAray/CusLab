from dataclasses import MISSING
from typing import Any, Dict, Optional, Tuple

import cusrl
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import numpy as np
import torch
from isaaclab.assets.articulation import Articulation
from isaaclab.managers import EventManager
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import ContactSensor
from isaaclab.sim import PhysxCfg, SimulationContext
from isaaclab.utils import string as string_utils
from isaaclab.utils.buffers import DelayBuffer
from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

from CusLab.assets.configs.unitree_g1 import G1_ACTION_SCALE
from CusLab.envs.adapters.unified_vec_env import UnifiedVecEnv
from CusLab.envs.base_config import SceneCfg
from CusLab.mdp.curriculum import update_terrain_levels
from CusLab.utils.circular_buffer import CircularBuffer
from CusLab.utils.multi_reward_manager import MultiRewardManager
from CusLab.utils.plotjuggler import PlotJugglerPublisher

from .g1_bydmimic_env_cfg import G1BydmimicEnvCfg
from .mimic_command import MotionCommand


class G1BydmimicEnv(UnifiedVecEnv):
    def __init__(self, cfg: G1BydmimicEnvCfg, headless: bool):
        print("~~~~~ init G1BaseEnv ~~~~~")

        super().__init__(
            num_envs=cfg.scene.num_envs,
            action_dim=cfg.policy_action_dim,
            device=cfg.device,
            max_episode_length=np.ceil(cfg.scene.max_episode_length_s / (cfg.sim.decimation * cfg.sim.dt)),
            autoreset=True,
            timestep=cfg.sim.decimation * cfg.sim.dt,
        )

        self.cfg = cfg
        self.scene_cfg = cfg.scene
        self.robot_cfg = cfg.robot
        self.noise_cfg = cfg.noise
        self.normalization_cfg = cfg.normalization
        self.domain_rand_cfg = cfg.domain_rand
        self.commands_cfg = cfg.commands
        self.termination_cfg = cfg.terminations

        if self.commands_cfg.motion_file is MISSING:
            raise ValueError("Motion file is required for tracking. Set G1BaseEnvCfg.commands.motion_file.")
        if self.commands_cfg.anchor_body_name is MISSING:
            self.commands_cfg.anchor_body_name = "torso_link"
        if self.commands_cfg.body_names is MISSING:
            self.commands_cfg.body_names = [
                "pelvis",
                "left_hip_roll_link",
                "left_knee_link",
                "left_ankle_roll_link",
                "right_hip_roll_link",
                "right_knee_link",
                "right_ankle_roll_link",
                "torso_link",
                "left_shoulder_roll_link",
                "left_elbow_link",
                "left_wrist_yaw_link",
                "right_shoulder_roll_link",
                "right_elbow_link",
                "right_wrist_yaw_link",
            ]

        self.decimation = cfg.sim.decimation
        self.device = cfg.device
        self.headless = headless
        self.physics_dt = cfg.sim.dt
        self.step_dt = cfg.sim.decimation * cfg.sim.dt
        self.num_envs = cfg.scene.num_envs
        self.policy_action_dim = cfg.policy_action_dim

        self.pj_publisher = PlotJugglerPublisher(cfg.publisher.enable, cfg.publisher.port)

        sim_cfg = sim_utils.SimulationCfg(
            device=self.device,
            dt=self.physics_dt,
            render_interval=self.decimation,
            physx=PhysxCfg(gpu_max_rigid_patch_count=cfg.sim.physx.gpu_max_rigid_patch_count),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
        )
        self.sim = SimulationContext(sim_cfg)
        scene_cfg = SceneCfg(config=self.scene_cfg, physics_dt=self.physics_dt, step_dt=self.step_dt)
        self.scene = InteractiveScene(scene_cfg)
        self.sim.reset()

        self._observation_dim = None
        self._state_dim = None

        self.robot: Articulation = self.scene["robot"]
        self.contact_sensor: ContactSensor = self.scene["contact_sensor"]
        self.contact_sensor.cfg.force_threshold = 10.0
        self.contact_sensor.cfg.debug_vis = True
        self.bfs_order = self.robot.data.joint_names
        self.dfs_order = cfg.robotjoints.dfs_order

        if not sorted(self.bfs_order) == sorted(self.dfs_order):
            bfs_set = set(self.bfs_order)
            dfs_set = set(self.dfs_order)
            missing_in_dfs = bfs_set - dfs_set
            missing_in_bfs = dfs_set - bfs_set
            raise ValueError(
                f"关节名不匹配！\nDFS列表中缺失的关节: {missing_in_dfs}\nBFS列表中缺失的关节: {missing_in_bfs}"
            )
        self.bfs_to_dfs_map = torch.tensor(
            [self.bfs_order.index(joint_name) for joint_name in self.dfs_order],
            dtype=torch.long,
            device=self.device,
        )
        self.dfs_to_bfs_map = torch.tensor(
            [self.dfs_order.index(joint_name) for joint_name in self.bfs_order],
            dtype=torch.long,
            device=self.device,
        )
        self.joint_names = self.bfs_order

        self.motion_command = MotionCommand(self.commands_cfg, self)
        self.command_generator = self.motion_command
        self.reward_manager = MultiRewardManager(cfg.reward, self)
        self.reward_dim = cfg.reward_dim
        self.spec_config["reward_dim"] = self.reward_dim

        self.init_buffers()
        obs, state = self.compute_observations()
        self._observation_dim = obs.shape[1]
        self._state_dim = state.shape[1]
        env_ids = torch.arange(self.num_envs, device=self.device)
        self.event_manager = EventManager(self.domain_rand_cfg.events, self)
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

        self.reset(env_ids)

    def __del__(self):
        if hasattr(self, "pj_publisher") and self.pj_publisher is not None:
            self.pj_publisher.close()

    def init_buffers(self):
        self.metrics = cusrl.utils.Metrics()
        self.max_episode_length_s = self.scene_cfg.max_episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.step_dt)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.robot_action_dim = self.robot.data.default_joint_pos.shape[1]
        self.clip_actions = self.normalization_cfg.clip_actions
        self.clip_obs = self.normalization_cfg.clip_observations

        # Compute action_scale in BFS order based on G1_ACTION_SCALE.
        action_scale = [1.0] * len(self.bfs_order)
        index_list, _, value_list = string_utils.resolve_matching_names_values(G1_ACTION_SCALE, self.joint_names)
        for index, value in zip(index_list, value_list):
            action_scale[index] = float(value)
        self.action_scale = torch.tensor(action_scale, device=self.device, dtype=torch.float32)

        self.action_buffer = DelayBuffer(
            self.domain_rand_cfg.action_delay.params["max_delay"],
            self.num_envs,
            device=self.device,
        )
        self.action_buffer.compute(
            torch.zeros(
                self.num_envs,
                self.policy_action_dim,
                dtype=torch.float,
                device=self.device,
                requires_grad=False,
            )
        )
        if self.domain_rand_cfg.action_delay.enable:
            time_lags = torch.randint(
                low=self.domain_rand_cfg.action_delay.params["min_delay"],
                high=self.domain_rand_cfg.action_delay.params["max_delay"] + 1,
                size=(self.num_envs,),
                dtype=torch.int,
                device=self.device,
            )
            self.action_buffer.set_time_lag(time_lags, torch.arange(self.num_envs, device=self.device))

        self.termination_body_ids = []
        for name in self.termination_cfg.body_names:
            if name not in self.motion_command.cfg.body_names:
                raise ValueError(f"Unknown termination body name: {name}")
            self.termination_body_ids.append(self.motion_command.cfg.body_names.index(name))
        self.termination_body_ids = torch.tensor(self.termination_body_ids, dtype=torch.long, device=self.device)

        self.obs_scales = self.normalization_cfg.obs_scales
        self.add_noise = self.noise_cfg.add_noise

        self.sim_step_counter = 0
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.terminated_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.action = torch.zeros(
            self.num_envs,
            self.policy_action_dim,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.init_obs_buffer()

    def init_obs_buffer(self):
        actor_obs, _ = self.compute_current_observations()
        if self.add_noise:
            noise_vec = torch.zeros_like(actor_obs[0])
            cmd_dim = self.motion_command.joint_pos.shape[1] * 2
            cursor = cmd_dim
            noise_vec[cursor : cursor + 3] = 0.25
            cursor += 3
            noise_vec[cursor : cursor + 6] = 0.05
            cursor += 6
            noise_vec[cursor : cursor + 3] = 0.5
            cursor += 3
            noise_vec[cursor : cursor + 3] = 0.2
            cursor += 3
            noise_vec[cursor : cursor + self.robot_action_dim] = 0.01
            cursor += self.robot_action_dim
            noise_vec[cursor : cursor + self.robot_action_dim] = 0.5
            cursor += self.robot_action_dim
            noise_vec[cursor : cursor + self.robot_action_dim] = 0.0
            self.noise_scale_vec = noise_vec

        self.actor_obs_buffer = CircularBuffer(
            max_len=self.robot_cfg.actor_obs_history_length,
            batch_size=self.num_envs,
            device=self.device,
        )
        self.critic_obs_buffer = CircularBuffer(
            max_len=self.robot_cfg.critic_obs_history_length,
            batch_size=self.num_envs,
            device=self.device,
        )

    def compute_current_observations(self):
        robot = self.robot
        # Motion joint targets are stored in BFS order; map to DFS for observations.
        joint_pos_cmd = self.motion_command.joint_pos[:, self.bfs_to_dfs_map]
        joint_vel_cmd = self.motion_command.joint_vel[:, self.bfs_to_dfs_map]
        command = torch.cat(
            [
                joint_pos_cmd,
                joint_vel_cmd,
            ],
            dim=-1,
        )
        motion_anchor_pos_b, motion_anchor_quat_b = subtract_frame_transforms(
            self.motion_command.robot_anchor_pos_w,
            self.motion_command.robot_anchor_quat_w,
            self.motion_command.anchor_pos_w,
            self.motion_command.anchor_quat_w,
        )
        motion_anchor_ori_b = matrix_from_quat(motion_anchor_quat_b)[..., :2].reshape(self.num_envs, -1)
        base_lin_vel = robot.data.root_lin_vel_b
        base_ang_vel = robot.data.root_ang_vel_b
        joint_pos_bfs = robot.data.joint_pos - robot.data.default_joint_pos
        joint_vel_bfs = robot.data.joint_vel - robot.data.default_joint_vel
        joint_pos = joint_pos_bfs[:, self.bfs_to_dfs_map]
        joint_vel = joint_vel_bfs[:, self.bfs_to_dfs_map]
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]
        current_actor_obs = torch.cat(
            [
                command * self.obs_scales.commands,
                motion_anchor_pos_b,
                motion_anchor_ori_b,
                base_lin_vel * self.obs_scales.lin_vel,
                base_ang_vel * self.obs_scales.ang_vel,
                joint_pos * self.obs_scales.joint_pos,
                joint_vel * self.obs_scales.joint_vel,
                action * self.obs_scales.actions,
            ],
            dim=-1,
        )

        num_bodies = len(self.motion_command.cfg.body_names)
        anchor_pos = self.motion_command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1)
        anchor_quat = self.motion_command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1)
        body_pos_b, body_quat_b = subtract_frame_transforms(
            anchor_pos,
            anchor_quat,
            self.motion_command.robot_body_pos_w,
            self.motion_command.robot_body_quat_w,
        )
        body_ori_b = matrix_from_quat(body_quat_b)[..., :2].reshape(self.num_envs, -1)
        current_critic_obs = torch.cat(
            [
                command * self.obs_scales.commands,
                motion_anchor_pos_b,
                motion_anchor_ori_b,
                body_pos_b.reshape(self.num_envs, -1),
                body_ori_b,
                base_lin_vel * self.obs_scales.lin_vel,
                base_ang_vel * self.obs_scales.ang_vel,
                joint_pos * self.obs_scales.joint_pos,
                joint_vel * self.obs_scales.joint_vel,
                action * self.obs_scales.actions,
            ],
            dim=-1,
        )

        return current_actor_obs, current_critic_obs

    def compute_observations(self, env_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        current_actor_obs, current_critic_obs = self.compute_current_observations()
        if self.add_noise:
            current_actor_obs += (2 * torch.rand_like(current_actor_obs) - 1) * self.noise_scale_vec

        if env_ids is None:
            # normal step, append to all envs
            self.actor_obs_buffer.append(current_actor_obs)
            self.critic_obs_buffer.append(current_critic_obs)
        else:
            self.actor_obs_buffer.append(current_actor_obs[env_ids], env_ids)
            self.critic_obs_buffer.append(current_critic_obs[env_ids], env_ids)

        actor_obs = self.actor_obs_buffer.buffer.reshape(self.num_envs, -1)
        critic_obs = self.critic_obs_buffer.buffer.reshape(self.num_envs, -1)

        actor_obs = torch.clip(actor_obs, -self.clip_obs, self.clip_obs)
        critic_obs = torch.clip(critic_obs, -self.clip_obs, self.clip_obs)

        return actor_obs, critic_obs

    def _reset_envs(
        self,
        env_ids: Optional[torch.Tensor],
        *,
        clear_termination: bool,
        compute_obs: bool,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int64)

        if len(env_ids) == 0:
            if compute_obs:
                actor_obs = torch.empty((0, self.observation_dim), device=self.device, dtype=torch.float32)
                critic_obs = torch.empty((0, self.state_dim), device=self.device, dtype=torch.float32)
                return actor_obs, critic_obs, {}
            return None, None, {}

        info = {"log": {}}
        if self.scene_cfg.terrain_generator is not None:
            if self.scene_cfg.terrain_generator.curriculum:
                terrain_levels = update_terrain_levels(self, env_ids)
                info["log"].update(terrain_levels)

        self.scene.reset(env_ids)
        if "reset" in self.event_manager.available_modes:
            self.event_manager.apply(
                mode="reset",
                env_ids=env_ids,
                dt=self.step_dt,
                global_env_step_count=self.sim_step_counter // self.decimation,
            )

        reward_extras = self.reward_manager.reset(env_ids)
        info["log"].update(reward_extras)
        info["time_outs"] = self.time_out_buf

        self.command_generator.reset(env_ids)
        self.event_manager.reset(env_ids)
        self.actor_obs_buffer.reset(env_ids)
        self.critic_obs_buffer.reset(env_ids)
        self.action_buffer.reset(env_ids)
        self.episode_length_buf[env_ids] = 0
        if clear_termination:
            self.terminated_buf[env_ids] = False
            self.time_out_buf[env_ids] = False

        self.scene.write_data_to_sim()
        self.sim.forward()

        actor_obs = None
        critic_obs = None
        if compute_obs:
            actor_obs, critic_obs = self.compute_observations(env_ids)

        self.metrics.update(info["log"])

        return actor_obs, critic_obs, info

    def _reset_internal(
        self, env_ids: Optional[torch.Tensor], compute_obs: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        actor_obs, critic_obs, info = self._reset_envs(env_ids, clear_termination=True, compute_obs=compute_obs)
        if compute_obs:
            return actor_obs, critic_obs, info
        return self._obs_buf[env_ids], self._state_buf[env_ids], info

    def _step_internal(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        delayed_actions = self.action_buffer.compute(actions)
        self.action = torch.clip(delayed_actions, -self.clip_actions, self.clip_actions).to(self.device)
        action_bfs = self.action[:, self.dfs_to_bfs_map]
        processed_actions = action_bfs * self.action_scale + self.robot.data.default_joint_pos

        for _ in range(self.decimation):
            self.sim_step_counter += 1
            self.robot.set_joint_position_target(processed_actions)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.physics_dt)

        if not self.headless:
            self.sim.render()

        info: Dict[str, Any] = {}
        self.episode_length_buf += 1

        self.terminated_buf, self.time_out_buf = self.check_reset()
        rewards = self.reward_manager.compute(self.step_dt)

        if self.pj_publisher.enabled:
            joint_pos_env0 = self.robot.data.joint_pos[0, self.bfs_to_dfs_map]
            actions_env0 = processed_actions[0, self.bfs_to_dfs_map]
            self.pj_publisher.send(
                (joint_pos_env0, "joint_"),
                (actions_env0, "action_"),
            )

        terminated = self.terminated_buf.unsqueeze(-1).clone()
        truncated = self.time_out_buf.unsqueeze(-1).clone()
        return rewards, terminated, truncated, info

    def _post_step(self) -> Tuple[torch.Tensor, torch.Tensor]:
        self.command_generator.compute(self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        obs, state = self.compute_observations()
        return obs, state

    def check_reset(self):
        command = self.motion_command
        anchor_pos_bad = torch.abs(command.anchor_pos_w[:, -1] - command.robot_anchor_pos_w[:, -1]) > (
            self.termination_cfg.anchor_pos_z_threshold
        )
        motion_projected_gravity_b = math_utils.quat_rotate_inverse(
            command.anchor_quat_w, self.robot.data.GRAVITY_VEC_W
        )
        robot_projected_gravity_b = math_utils.quat_rotate_inverse(
            command.robot_anchor_quat_w, self.robot.data.GRAVITY_VEC_W
        )
        anchor_ori_bad = (motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2]).abs() > (
            self.termination_cfg.anchor_ori_threshold
        )
        if len(self.termination_body_ids) > 0:
            body_pos_error = torch.abs(
                command.body_pos_relative_w[:, self.termination_body_ids, -1]
                - command.robot_body_pos_w[:, self.termination_body_ids, -1]
            )
            body_pos_bad = torch.any(body_pos_error > self.termination_cfg.body_pos_z_threshold, dim=-1)
        else:
            body_pos_bad = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        terminated_buf = anchor_pos_bad | anchor_ori_bad | body_pos_bad
        time_out_buf = self.episode_length_buf >= self.max_episode_length
        return terminated_buf, time_out_buf

    def get_observations(self) -> tuple[torch.Tensor, torch.Tensor]:
        obs, state = self.compute_observations()
        return obs, state

    def get_metrics(self) -> dict[str, float]:
        metrics = self.metrics.summary()
        self.metrics.clear()
        return metrics

    @property
    def observation_dim(self) -> int:
        return self._observation_dim

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def update_spec_for_export(self):
        action_normalization_scale = self.action_scale[self.bfs_to_dfs_map].clone()
        action_normalization_shift = torch.zeros_like(action_normalization_scale)
        self.spec_config["action_denormalization"] = (
            action_normalization_scale,
            action_normalization_shift,
        )

        # Motion joint targets are stored in BFS order; map to DFS for export.
        joint_pos_cmd = self.motion_command.joint_pos[:, self.bfs_to_dfs_map]
        joint_vel_cmd = self.motion_command.joint_vel[:, self.bfs_to_dfs_map]
        command = torch.cat([joint_pos_cmd, joint_vel_cmd], dim=-1)

        base_lin_vel = self.robot.data.root_lin_vel_b
        base_ang_vel = self.robot.data.root_ang_vel_b
        joint_pos_bfs = self.robot.data.joint_pos - self.robot.data.default_joint_pos
        joint_vel_bfs = self.robot.data.joint_vel - self.robot.data.default_joint_vel
        joint_pos = joint_pos_bfs[:, self.bfs_to_dfs_map]
        joint_vel = joint_vel_bfs[:, self.bfs_to_dfs_map]
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]
        clipped_actions = torch.clip(action, -self.clip_actions, self.clip_actions).to(self.device)
        default_joint_pos_dfs = self.robot.data.default_joint_pos[0, self.bfs_to_dfs_map]
        default_joint_vel_dfs = self.robot.data.default_joint_vel[0, self.bfs_to_dfs_map]
        action_scale_dfs = self.action_scale[self.bfs_to_dfs_map]
        joint_pos_target = clipped_actions * action_scale_dfs + default_joint_pos_dfs

        motion_anchor_pos_b = torch.zeros(3, device=self.device, dtype=torch.float)
        motion_anchor_ori_b = torch.zeros(6, device=self.device, dtype=torch.float)
        obs_denormalization_shift = torch.cat(
            [
                torch.zeros_like(command[0, :], device=self.device, dtype=torch.float),
                motion_anchor_pos_b,
                motion_anchor_ori_b,
                torch.zeros_like(base_lin_vel[0, :], device=self.device, dtype=torch.float),
                torch.zeros_like(base_ang_vel[0, :], device=self.device, dtype=torch.float),
                default_joint_pos_dfs,
                default_joint_vel_dfs,
                torch.zeros_like(joint_pos_target[0, :], device=self.device, dtype=torch.float),
            ],
            dim=-1,
        )
        obs_denormalization_scale = torch.cat(
            [
                torch.ones_like(command[0, :]) / self.obs_scales.commands,
                torch.ones_like(motion_anchor_pos_b),
                torch.ones_like(motion_anchor_ori_b),
                torch.ones_like(base_lin_vel[0, :]) / self.obs_scales.lin_vel,
                torch.ones_like(base_ang_vel[0, :]) / self.obs_scales.ang_vel,
                torch.ones_like(joint_pos[0, :]) / self.obs_scales.joint_pos,
                torch.ones_like(joint_vel[0, :]) / self.obs_scales.joint_vel,
                torch.ones_like(joint_pos_target[0, :]) / self.obs_scales.actions,
            ],
            dim=-1,
        )
        self.spec_config["observation_normalization"] = (
            obs_denormalization_scale,
            obs_denormalization_shift,
        )
