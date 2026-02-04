from typing import Any, Dict, Optional, Tuple

import cusrl
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import numpy as np
import torch
from cusrl.hook.symmetry import SymmetryDef
from isaaclab.assets.articulation import Articulation
from isaaclab.managers import EventManager
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import ContactSensor
from isaaclab.sim import PhysxCfg, SimulationContext
from isaaclab.utils.buffers import DelayBuffer

from CusLab.envs.adapters.unified_vec_env import UnifiedVecEnv
from CusLab.envs.base_config import SceneCfg
from CusLab.mdp.commands import Se3MixedWithControllerCommand, Se3MixedWithControllerCommandwithStopSignal
from CusLab.mdp.curriculum import update_command_levels, update_terrain_levels
from CusLab.terrains.utils.terrain_height_map import TerrainHeightMap
from CusLab.utils.circular_buffer import CircularBuffer
from CusLab.utils.multi_reward_manager import MultiRewardManager
from CusLab.utils.plotjuggler import PlotJugglerPublisher

from .b2_heightmap_env_cfg import B2HeightmapEnvCfg


class B2HeightmapEnv(UnifiedVecEnv):
    def __init__(self, cfg: B2HeightmapEnvCfg, headless: bool):
        print("~~~~~ init B2 Omni Env ~~~~~")

        super().__init__(
            num_envs=cfg.scene.num_envs,
            action_dim=cfg.policy_action_dim,
            device=cfg.device,
            max_episode_length=np.ceil(cfg.scene.max_episode_length_s / (cfg.sim.decimation * cfg.sim.dt)),
            timestep=cfg.sim.decimation * cfg.sim.dt,
            autoreset=True,
        )

        self.scene_cfg = cfg.scene
        self.robot_cfg = cfg.robot
        self.noise_cfg = cfg.noise
        self.normalization_cfg = cfg.normalization
        self.domain_rand_cfg = cfg.domain_rand
        self.commands_cfg = cfg.commands

        self.decimation = cfg.sim.decimation
        self.device = cfg.device
        self.headless = headless
        self.physics_dt = cfg.sim.dt
        self.step_dt = cfg.sim.decimation * cfg.sim.dt
        self.num_envs = cfg.scene.num_envs
        self.policy_action_dim = cfg.policy_action_dim

        self.terrain_pitch = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.terrain_roll = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.root_terrain_height = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.feet_terrain_height = torch.zeros((self.num_envs, 4), dtype=torch.float, device=self.device)
        self.FL_terrain_height = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.FR_terrain_height = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.RL_terrain_height = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.RR_terrain_height = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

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

        self.terrain_height_map = None
        self.heightmap_visualizer = None
        self.local_heightmap_visualizer = None

        if self.scene_cfg.terrain_heightmap.enable_terrain_heightmap:
            print("[INFO] Global terrain height map building")
            self.terrain_height_map = TerrainHeightMap(
                terrain=self.scene.terrain,
                resolution=self.scene_cfg.terrain_heightmap.global_resolution,
                z_margin=self.scene_cfg.terrain_heightmap.z_margin,
                device=self.device,
            )
            print(f"[INFO] Height map built with shape: {self.terrain_height_map.heights.shape}")

            # Compute blurred version if needed
            if self.scene_cfg.terrain_heightmap.compute_blurred:
                print(
                    f"[INFO] Computing blurred height map (kernel={self.scene_cfg.terrain_heightmap.blur_kernel_size}, sigma={self.scene_cfg.terrain_heightmap.blur_sigma}, uniform={self.scene_cfg.terrain_heightmap.use_uniform_kernel})"
                )
                self.terrain_height_map.compute_blurred(
                    kernel_size=self.scene_cfg.terrain_heightmap.blur_kernel_size,
                    sigma=self.scene_cfg.terrain_heightmap.blur_sigma,
                    use_uniform_kernel=self.scene_cfg.terrain_heightmap.use_uniform_kernel,
                )
                print(f"[INFO] Blurred height map computed")
            print("[INFO] Global terrain height map built")

            # Setup visualization if requested
            if self.scene_cfg.terrain_heightmap.terrain_visualization_mode != "none" and not self.headless:
                self.setup_terrain_heightmap_visualization()

            if self.scene_cfg.terrain_heightmap.visualize_local_patches and not self.headless:
                self.setup_local_heightmap_visualization()

        self._observation_dim = None
        self._state_dim = None

        self.robot: Articulation = self.scene["robot"]
        self.contact_sensor: ContactSensor = self.scene["contact_sensor"]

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

        self.use_stop_signal = cfg.use_stop_signal
        if self.use_stop_signal:
            self.command_generator = Se3MixedWithControllerCommandwithStopSignal(self.commands_cfg, self)
        else:
            self.command_generator = Se3MixedWithControllerCommand(self.commands_cfg, self)

        self.reward_manager = MultiRewardManager(cfg.reward, self)
        self.reward_dim = cfg.reward_dim
        self.spec_config["reward_dim"] = self.reward_dim
        self.init_buffers()
        obs, state = self.compute_observations()
        self._observation_dim = obs.shape[1]
        self._state_dim = state.shape[1]
        self._add_env_mirror_spec()

        if self.use_stop_signal:
            self.spec_config["observation_stat_groups"] = [slice(49, 270)]
            self.spec_config["state_stat_groups"] = [slice(56, 277)]
        else:
            self.spec_config["observation_stat_groups"] = [slice(48, 269)]
            self.spec_config["state_stat_groups"] = [slice(55, 276)]

        self.event_manager = EventManager(self.domain_rand_cfg.events, self)
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

        env_ids = torch.arange(self.num_envs, device=self.device)
        self.reset(env_ids)

    def __del__(self):
        if hasattr(self, "pj_publisher") and self.pj_publisher is not None:
            self.pj_publisher.close()

    def _add_env_mirror_spec(self):
        # fmt: off
        self.spec_config["mirror_action"] = SymmetryDef(
            destination_indices=[3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8],
            flipped_indices=[0, 3, 6, 9],
        )

        offset = 1 if self.use_stop_signal else 0
        temp_origin=[
            15, 16, 17, 12, 13, 14, 21, 22, 23, 18, 19, 20,  # 12–23: joint_pos
            27, 28, 29, 24, 25, 26, 33, 34, 35, 30, 31, 32,  # 24–35: joint_vel
            39, 40, 41, 36, 37, 38, 45, 46, 47, 42, 43, 44  # 36–47: action]
        ]
        obs_mirrored_indices = (
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]  # 0–2: ang_vel, 3-5 gravity, 6-11 command
                + ([12] if self.use_stop_signal else [])  # if use stop signal, 12: stop signal
                + [x + offset for x in temp_origin]
        )
        temp_origin =[
            12, 15, 18, 21,  # joint_pos
            24, 27, 30, 33,  # joint_vel
            36, 39, 42, 45  # action
        ]
        obs_flipped_indices = (
                [0, 2, 4, 7, 8, 11,]  # roll ang_vel, yaw ang_vel, gravity_y, command_y, command_yaw, command_roll
                + [x + offset for x in temp_origin]
        )

        base = len(obs_mirrored_indices)
        privilege_mirrored_indices = [0, 1, 2, 4, 3, 6, 5] # 0-2 root_lin_vel, 3-6 feet_contact
        state_mirrored_indices = obs_mirrored_indices + [base + i for i in privilege_mirrored_indices]
        privilege_flipped_indices = [1] # y axis lin_vel
        state_flipped_indices = obs_flipped_indices + [base + i for i in privilege_flipped_indices]

        if self.scene_cfg.terrain_heightmap.enable_terrain_heightmap:
            obs_new,state_new = self._generate_elevation_map_mirror_indices(
                self.grid_width, self.grid_length,len(obs_mirrored_indices),len(state_mirrored_indices)
            )
            obs_mirrored_indices += obs_new
            state_mirrored_indices += state_new

        obs_history_mirror_indices, obs_history_flipped_indices = self._create_history_symmetry(
            obs_mirrored_indices,
            obs_flipped_indices,
            self.robot_cfg.actor_obs_history_length,
            int(self.observation_dim / self.robot_cfg.actor_obs_history_length),
        )
        self.spec_config["mirror_observation"] = SymmetryDef(
            destination_indices=obs_history_mirror_indices,
            flipped_indices=obs_history_flipped_indices,
        )
        state_history_mirror_indices, state_history_flipped_indices = self._create_history_symmetry(
            state_mirrored_indices,
            state_flipped_indices,
            self.robot_cfg.critic_obs_history_length,
            int(self.state_dim / self.robot_cfg.critic_obs_history_length),
        )
        self.spec_config["mirror_state"] = SymmetryDef(
            destination_indices=state_history_mirror_indices,
            flipped_indices=state_history_flipped_indices,
        )
        # fmt: on

    def _generate_elevation_map_mirror_indices(
        self,
        grid_width: int,
        grid_length: int,
        obs_offset: int = 0,
        state_offset: int = 0,
    ) -> tuple[list[int], list[int]]:
        if grid_width <= 0 or grid_length <= 0:
            raise ValueError("grid_width and grid_length must be positive")
        n = grid_width * grid_length
        base = [(i // grid_width) * grid_width + (grid_width - 1 - (i % grid_width)) for i in range(n)]
        return (
            [obs_offset + m for m in base],
            [state_offset + m for m in base],
        )

    def _create_history_symmetry(
        self,
        single_dest_indices: list[int],
        single_flipped_indices: list[int],
        history_length: int,
        single_dim: int,
    ):
        history_dest_indices = []
        history_flipped_indices = []
        for i in range(history_length):
            offset = i * single_dim
            history_dest_indices.extend([idx + offset for idx in single_dest_indices])
            history_flipped_indices.extend([idx + offset for idx in single_flipped_indices])
        return history_dest_indices, history_flipped_indices

    def init_buffers(self):
        self.metrics = cusrl.utils.Metrics()
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.max_episode_length_s = self.scene_cfg.max_episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.step_dt)

        self.robot_action_dim = self.robot.data.default_joint_pos.shape[1]
        self.clip_actions = self.normalization_cfg.clip_actions
        self.clip_obs = self.normalization_cfg.clip_observations

        self.action_scale_dfs = torch.tensor(self.robot_cfg.action_scale, dtype=torch.float, device=self.device)
        self.action_scale_bfs = self.action_scale_dfs[self.dfs_to_bfs_map]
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

        self.robot_scene = SceneEntityCfg(name="robot")
        self.robot_scene.resolve(self.scene)
        self.termination_contact_cfg = SceneEntityCfg(
            name="contact_sensor",
            body_names=self.robot_cfg.terminate_contacts_body_names,
        )
        self.termination_contact_cfg.resolve(self.scene)
        self.feet_contact_cfg = SceneEntityCfg(name="contact_sensor", body_names=self.robot_cfg.feet_body_names)
        self.feet_contact_cfg.resolve(self.scene)
        self.feet_cfg = SceneEntityCfg(name="robot", body_names=self.robot_cfg.feet_body_names)
        self.feet_cfg.resolve(self.scene)

        self.obs_scales = self.normalization_cfg.obs_scales
        self.add_noise = self.noise_cfg.add_noise

        self.sim_step_counter = 0
        self.time_out_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.terminated_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.action = torch.zeros(
            self.num_envs,
            self.policy_action_dim,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        if self.scene_cfg.terrain_heightmap.enable_terrain_heightmap:
            length, width = self.scene_cfg.terrain_heightmap.local_height_patch_size
            self.grid_width = round(width / self.scene_cfg.terrain_heightmap.local_height_patch_resolution) + 1
            self.grid_length = round(length / self.scene_cfg.terrain_heightmap.local_height_patch_resolution) + 1
        print(f"grid_width: {self.grid_width}, grid_length: {self.grid_length}")

        self.init_obs_buffer()

    def init_obs_buffer(self):
        if self.add_noise:
            actor_obs, _ = self.compute_current_observations()
            noise_vec = torch.zeros_like(actor_obs[0])
            noise_scales = self.noise_cfg.noise_scales
            idx = 0
            noise_vec[idx : idx + 3] = noise_scales.ang_vel
            idx += 3
            noise_vec[idx : idx + 3] = noise_scales.projected_gravity
            idx += 3
            if self.use_stop_signal:
                noise_vec[idx : idx + 7] = 0  # plus stop command
                idx += 7
            else:
                noise_vec[idx : idx + 6] = 0
                idx += 6
            noise_vec[idx : idx + self.robot_action_dim] = noise_scales.joint_pos
            idx += self.robot_action_dim
            noise_vec[idx : idx + self.robot_action_dim] = noise_scales.joint_vel
            idx += self.robot_action_dim
            noise_vec[idx : idx + self.robot_action_dim] = 0.0  # action
            idx += self.robot_action_dim
            self.noise_scale_vec = noise_vec

            if self.scene_cfg.terrain_heightmap.enable_terrain_heightmap:
                height_scan_noise_vec = torch.zeros(
                    self.num_envs,
                    self.grid_width * self.grid_length,
                    dtype=torch.float,
                    device=self.device,
                )
                height_scan_noise_vec[:] = noise_scales.height_scan * self.obs_scales.height_scan
                self.height_scan_noise_vec = height_scan_noise_vec
        else:
            self.compute_current_observations()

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
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        ang_vel = robot.data.root_ang_vel_b
        projected_gravity = robot.data.projected_gravity_b
        command = self.command_generator.command
        joint_pos_bfs = robot.data.joint_pos - robot.data.default_joint_pos
        joint_pos = joint_pos_bfs[:, self.bfs_to_dfs_map]
        joint_vel_bfs = robot.data.joint_vel - robot.data.default_joint_vel
        joint_vel = joint_vel_bfs[:, self.bfs_to_dfs_map]
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]
        current_actor_obs = torch.cat(
            [
                ang_vel * self.obs_scales.ang_vel,
                projected_gravity * self.obs_scales.projected_gravity,
                command * self.obs_scales.commands,
                joint_pos * self.obs_scales.joint_pos,
                joint_vel * self.obs_scales.joint_vel,
                action * self.obs_scales.actions,
            ],
            dim=-1,
        )

        root_lin_vel = robot.data.root_lin_vel_b
        feet_contact = (
            torch.max(
                torch.norm(net_contact_forces[:, :, self.feet_contact_cfg.body_ids], dim=-1),
                dim=1,
            )[0]
            > 0.5
        )
        current_critic_obs = torch.cat(
            [current_actor_obs, root_lin_vel * self.obs_scales.lin_vel, feet_contact],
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

        if self.scene_cfg.terrain_heightmap.enable_terrain_heightmap:

            centers_xy = self.robot.data.root_pos_w[:, :2]
            roll, pitch, yaw = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w)
            local_heights, _, _, _ = self.terrain_height_map.sample_local_heights(
                centers_xy=centers_xy, yaw=yaw, use_blurred=False, return_statistics=False, return_positions=False
            )

            local_heights = local_heights.permute(0, 2, 1).reshape(self.num_envs, -1)  # y first

            self.terrain_pitch, self.terrain_roll = self.get_terrain_roll_pitch(return_mask=False)

            self.root_terrain_height = self.terrain_height_map.sample_heights(
                centers_xy, use_blurred=True, fill_value=0.0
            )

            feet_pos_xy = self.robot.data.body_pos_w[:, self.feet_cfg.body_ids, :2]
            self.FL_terrain_height = self.terrain_height_map.sample_heights(
                feet_pos_xy[:, 0, :], use_blurred=True
            ).unsqueeze(1)
            self.FR_terrain_height = self.terrain_height_map.sample_heights(
                feet_pos_xy[:, 1, :], use_blurred=True
            ).unsqueeze(1)
            self.RL_terrain_height = self.terrain_height_map.sample_heights(
                feet_pos_xy[:, 2, :], use_blurred=True
            ).unsqueeze(1)
            self.RR_terrain_height = self.terrain_height_map.sample_heights(
                feet_pos_xy[:, 3, :], use_blurred=True
            ).unsqueeze(1)

            self.feet_terrain_height = torch.cat(
                (self.FL_terrain_height, self.FR_terrain_height, self.RL_terrain_height, self.RR_terrain_height), dim=1
            )

            height_scan_raw = local_heights
            height_scan_clipped = torch.clip(height_scan_raw, -5.0, 5.0)
            height_scan_safe = torch.where(
                torch.isfinite(height_scan_clipped), height_scan_clipped, torch.full_like(height_scan_clipped, 0)
            )
            height_scan_safe -= height_scan_safe.mean(dim=1, keepdim=True)
            height_scan = height_scan_safe * self.obs_scales.height_scan

            critic_obs = torch.cat([critic_obs, height_scan], dim=-1)
            if self.add_noise:
                height_scan += (2 * torch.rand_like(height_scan) - 1) * self.height_scan_noise_vec
            actor_obs = torch.cat([actor_obs, height_scan], dim=-1)

        actor_obs = torch.clip(actor_obs, -self.clip_obs, self.clip_obs)
        critic_obs = torch.clip(critic_obs, -self.clip_obs, self.clip_obs)

        return actor_obs, critic_obs

    def _reset_internal(
        self, env_ids: Optional[torch.Tensor], compute_obs: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)

        if len(env_ids) == 0:
            actor_obs = torch.empty((0, self.observation_dim), device=self.device, dtype=torch.float32)
            critic_obs = torch.empty((0, self.state_dim), device=self.device, dtype=torch.float32)
            return actor_obs, critic_obs, {}

        info = {"log": {}}
        if self.scene_cfg.terrain_generator is not None:
            if self.scene_cfg.terrain_generator.curriculum:
                terrain_levels = update_terrain_levels(self, env_ids)
                info["log"].update(terrain_levels)
        if self.commands_cfg.curriculum_flag:
            command_levels = update_command_levels(self, env_ids)
            info["log"].update(command_levels)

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

        self.terrain_pitch = 0
        self.terrain_roll = 0

        self.scene.write_data_to_sim()
        self.sim.forward()

        if compute_obs:
            actor_obs, critic_obs = self.compute_observations(env_ids)
            self.metrics.update(info["log"])
            return actor_obs[env_ids], critic_obs[env_ids], info

        self.metrics.update(info["log"])
        return self._obs_buf[env_ids], self._state_buf[env_ids], info

    def _step_internal(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:

        delayed_actions = self.action_buffer.compute(actions)[:, self.dfs_to_bfs_map]
        self.action = torch.clip(delayed_actions, -self.clip_actions, self.clip_actions).to(self.device)
        processed_actions = self.action * self.action_scale_bfs + self.robot.data.default_joint_pos

        for _ in range(self.decimation):
            self.sim_step_counter += 1
            self.robot.set_joint_position_target(processed_actions)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.physics_dt)

        if not self.headless:
            self.sim.render()

        info = {}
        self.episode_length_buf += 1
        self.terminated_buf, self.time_out_buf = self.check_reset()
        if self.reward_dim == 1:
            rewards = self.reward_manager.compute(self.step_dt)
        else:
            # sparse rewards are preferred
            rewards = self.reward_manager.compute(self.step_dt, ["stay_alive"])

        if self.pj_publisher.enabled:
            joint_pos_env0_dfs = self.robot.data.joint_pos[0, self.bfs_to_dfs_map]
            actions_env0_dfs = processed_actions[0, self.bfs_to_dfs_map]
            self.pj_publisher.send(
                (joint_pos_env0_dfs, "joint_"),
                (actions_env0_dfs, "action_"),
            )

        return (
            rewards,
            self.terminated_buf.unsqueeze(-1),
            self.time_out_buf.unsqueeze(-1),
            info,
        )

    def _post_step(self) -> Tuple[torch.Tensor, torch.Tensor]:
        self.command_generator.compute(self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        obs, state = self.compute_observations()
        if self.scene_cfg.terrain_heightmap.enable_terrain_heightmap:
            if self.scene_cfg.terrain_heightmap.visualize_local_patches and not self.headless:
                self.update_local_heightmap_visualization()

        return obs, state

    def check_reset(self):

        roll, pitch, _ = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w)
        roll = math_utils.wrap_to_pi(roll)
        pitch = math_utils.wrap_to_pi(pitch)
        terminated_buf = torch.abs(pitch) > 1.57
        terminated_buf |= torch.abs(roll) > 1.57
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
        action_normalization_scale = self.action_scale_dfs.clone()
        action_normalization_shift = self.robot.data.default_joint_pos[0, self.bfs_to_dfs_map]
        self.spec_config["action_denormalization"] = (
            action_normalization_scale,
            action_normalization_shift,
        )

        dummy_ang_vel = self.robot.data.root_ang_vel_b
        dummy_gravity = self.robot.data.projected_gravity_b
        dummy_command = self.command_generator.command
        dummy_joint_pos = self.robot.data.joint_pos
        dummy_joint_vel = self.robot.data.joint_vel
        obs_denormalization_shift = torch.cat(
            [
                torch.zeros_like(dummy_ang_vel[0, :], dtype=torch.float, device=self.device),
                torch.zeros_like(dummy_gravity[0, :], dtype=torch.float, device=self.device),
                torch.zeros_like(dummy_command[0, :], dtype=torch.float, device=self.device),
                self.robot.data.default_joint_pos[0, self.bfs_to_dfs_map],
                self.robot.data.default_joint_vel[0, self.bfs_to_dfs_map],
                action_normalization_shift,
                torch.zeros(self.grid_width * self.grid_length, dtype=torch.float, device=self.device),
            ],
            dim=-1,
        )
        obs_denormalization_scale = torch.cat(
            [
                torch.ones_like(dummy_ang_vel[0, :]) / self.obs_scales.ang_vel,
                torch.ones_like(dummy_gravity[0, :]) / self.obs_scales.projected_gravity,
                torch.ones_like(dummy_command[0, :]) / self.obs_scales.commands,
                torch.ones_like(dummy_joint_pos[0, :]) / self.obs_scales.joint_pos,
                torch.ones_like(dummy_joint_vel[0, :]) / self.obs_scales.joint_vel,
                action_normalization_scale / self.obs_scales.actions,
                torch.ones(self.grid_width * self.grid_length, dtype=torch.float, device=self.device)
                / self.obs_scales.height_scan,
            ],
            dim=-1,
        )
        self.spec_config["observation_normalization"] = (
            obs_denormalization_scale,
            obs_denormalization_shift,
        )

    def setup_terrain_heightmap_visualization(self):
        """Setup height map visualization based on configuration."""
        if self.terrain_height_map is None:
            print("[WARN] Height map not available for visualization")
            return

        vis_cfg = self.scene_cfg.terrain_heightmap

        # Determine which heights to visualize
        if vis_cfg.terrain_visualization_mode == "original":
            heights = self.terrain_height_map.heights
            color = vis_cfg.vis_original_color
            print(f"[INFO] Visualizing original height map")
        elif vis_cfg.terrain_visualization_mode == "blurred":
            if self.terrain_height_map.heights_blurred is None:
                print("[WARN] Blurred height map not computed, falling back to original")
                heights = self.terrain_height_map.heights
                color = vis_cfg.vis_original_color
            else:
                heights = self.terrain_height_map.heights_blurred
                color = vis_cfg.vis_blurred_color
                print(f"[INFO] Visualizing blurred height map")
        else:
            return

        # Get point cloud
        grid_x, grid_y = torch.meshgrid(
            self.terrain_height_map.x_coords, self.terrain_height_map.y_coords, indexing="xy"
        )
        points = torch.stack((grid_x.reshape(-1), grid_y.reshape(-1), heights.reshape(-1)), dim=-1)

        # Filter out NaN points
        mask = ~torch.isnan(points[:, 2])
        valid_points = points[mask]

        if valid_points.numel() == 0:
            print("[WARN] No valid points in height map")
            return

        num_points = valid_points.shape[0]

        # Limit visualization points to max_visualization_points
        max_points = vis_cfg.max_visualization_points
        if num_points > max_points:
            if vis_cfg.sampling_strategy == "random":
                # Random sampling for uniform distribution across terrain
                indices = torch.randperm(num_points, device=self.device)[:max_points]
                display_points = valid_points[indices]
                print(f"[INFO] Random sampling: {max_points} / {num_points} points ({max_points/num_points*100:.1f}%)")
            elif vis_cfg.sampling_strategy == "sequential":
                # Sequential sampling - start from a random center point
                # Use OS random source for true randomization across runs
                import os

                random_bytes = os.urandom(4)
                random_seed = int.from_bytes(random_bytes, byteorder="big")
                generator = torch.Generator(device=self.device).manual_seed(random_seed)
                start_idx = torch.randint(
                    0, max(1, num_points - max_points), (1,), generator=generator, device=self.device
                ).item()
                display_points = valid_points[start_idx : start_idx + max_points]
                print(
                    f"[INFO] Sequential sampling: {max_points} / {num_points} points ({max_points/num_points*100:.1f}%) starting from index {start_idx} (seed={random_seed})"
                )
            else:
                # Fallback to random
                indices = torch.randperm(num_points, device=self.device)[:max_points]
                display_points = valid_points[indices]
                print(f"[WARN] Unknown sampling strategy '{vis_cfg.sampling_strategy}', using random")
        else:
            display_points = valid_points
            print(f"[INFO] Visualizing all {num_points} points")

        # Create visualization markers
        marker_cfg = VisualizationMarkersCfg(
            prim_path=f"/Visuals/HeightMap_{vis_cfg.terrain_visualization_mode}",
            markers={
                "height_point": sim_utils.SphereCfg(
                    radius=vis_cfg.vis_sphere_radius,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                )
            },
        )
        self.heightmap_visualizer = VisualizationMarkers(marker_cfg)
        self.heightmap_visualizer.visualize(translations=display_points)

    def setup_local_heightmap_visualization(self):
        """Setup visualization markers for per-robot local height patches."""
        vis_cfg = self.scene_cfg.terrain_heightmap
        marker_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/B2OmniLocalHeightMap",
            markers={
                "local_patch": sim_utils.SphereCfg(
                    radius=vis_cfg.vis_local_patch_sphere_radius,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
                )
            },
        )
        self.local_heightmap_visualizer = VisualizationMarkers(marker_cfg)
        print(
            "[INFO] Local height patch visualization enabled "
            f"(size={vis_cfg.local_height_patch_size}, resolution={vis_cfg.local_height_patch_resolution})"
        )

    def update_local_heightmap_visualization(self):
        """Update per-robot local height patch markers."""
        if self.local_heightmap_visualizer is None or self.terrain_height_map is None:
            return

        vis_cfg = self.scene_cfg.terrain_heightmap

        centers_xy = self.robot.data.root_pos_w[:, :2]
        _, _, yaw = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w)
        _, _, mask, positions = self.terrain_height_map.sample_local_heights(
            centers_xy=centers_xy,
            yaw=yaw,
            patch_size=vis_cfg.local_height_patch_size,
            patch_resolution=vis_cfg.local_height_patch_resolution,
            use_blurred=False,
            fill_value=10.0,
            return_mask=True,
            # return_statistics=True,
            return_positions=True,
        )

        valid = mask & torch.isfinite(positions[..., 2])
        points = positions[valid]

        if points.numel() == 0:
            return

        self.local_heightmap_visualizer.visualize(translations=points)

    def get_terrain_roll_pitch(
        self,
        *,
        forward_distance: float = 0.8,
        lateral_distance: float = 0.6,
        use_blurred: bool = True,
        fill_value: float = 0.0,
        return_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Estimate terrain pitch/roll angles under each robot.

        Args:
            forward_distance: Front/back sampling distance (meters), default 0.8.
            lateral_distance: Left/right sampling distance (meters), default 0.6.
            use_blurred: Whether to use blurred height map for smoother estimates.
            fill_value: Fill value for out-of-bounds/invalid samples, default 0.0.
            return_mask: If True, also return a validity mask for pitch/roll.

        Returns:
            pitch_angles: Shape (N,) pitch angles (radians). Positive means nose-up (downhill).
            roll_angles: Shape (N,) roll angles (radians). Positive means tilt-left.
            mask (optional): Shape (N, 2) bool mask for (pitch, roll).
        """

        if self.terrain_height_map is None:
            raise RuntimeError(
                "Terrain height map is not available. "
                "Make sure scene_cfg.heightmap_visualizer.enable_height_scan is set to True."
            )

        centers = self.robot.data.root_pos_w[:, :2]
        _, _, yaw = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w)

        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)

        forward = torch.stack((cos_yaw, sin_yaw), dim=-1)
        lateral = torch.stack((-sin_yaw, cos_yaw), dim=-1)

        front_pos = centers + forward * forward_distance
        rear_pos = centers - forward * forward_distance
        left_pos = centers + lateral * lateral_distance
        right_pos = centers - lateral * lateral_distance

        sample_positions = torch.stack((front_pos, rear_pos, left_pos, right_pos), dim=1).reshape(-1, 2)

        samples, mask = self.terrain_height_map.sample_heights(
            sample_positions,
            use_blurred=use_blurred,
            fill_value=None,
            return_mask=True,
        )

        samples = samples.view(self.num_envs, 4)
        mask = mask.view(self.num_envs, 4)

        if fill_value is not None:
            fill = torch.tensor(fill_value, device=self.device, dtype=samples.dtype)
            samples = torch.where(mask, samples, fill)

        forward_span = torch.tensor(2 * forward_distance, device=self.device, dtype=samples.dtype)
        lateral_span = torch.tensor(2 * lateral_distance, device=self.device, dtype=samples.dtype)

        # Note: pitch is negated to match robot's pitch convention
        # When terrain slopes upward (front higher than rear), robot pitches down (negative)
        pitch_delta = samples[:, 1] - samples[:, 0]  # rear - front (negated for robot convention)
        roll_delta = samples[:, 2] - samples[:, 3]  # left - right

        pitch_angles = torch.atan2(pitch_delta, forward_span)
        roll_angles = torch.atan2(roll_delta, lateral_span)

        if fill_value is not None:
            invalid_pitch = ~(mask[:, 0] & mask[:, 1])
            invalid_roll = ~(mask[:, 2] & mask[:, 3])
            pitch_angles = torch.where(invalid_pitch, fill, pitch_angles)
            roll_angles = torch.where(invalid_roll, fill, roll_angles)

        if return_mask:
            angle_mask = torch.stack((mask[:, 0] & mask[:, 1], mask[:, 2] & mask[:, 3]), dim=-1)
            return pitch_angles, roll_angles, angle_mask
        return pitch_angles, roll_angles
