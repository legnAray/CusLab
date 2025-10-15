from collections.abc import Sequence
from typing import Any, Dict, Optional, Tuple

import cusrl
import isaaclab.sim as sim_utils
import numpy as np
import torch
import zmq
from cusrl.hook.symmetry import SymmetryDef
from isaaclab.assets.articulation import Articulation
from isaaclab.managers import EventManager
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.sim import PhysxCfg, SimulationContext
from isaaclab.utils.buffers import CircularBuffer, DelayBuffer

from CusLab.envs.adapters.unified_vec_env import UnifiedVecEnv
from CusLab.envs.base_config import SceneCfg
from CusLab.mdp.commands import VelocityWithControllerCommand
from CusLab.utils.multi_reward_manager import MultiRewardManager

from .g1_base_env_cfg import G1BaseEnvCfg


class G1BaseEnv(UnifiedVecEnv):
    def __init__(self, cfg: G1BaseEnvCfg, headless: bool):
        print("~~~~~ init G1BaseEnv ~~~~~")

        super().__init__(
            num_envs=cfg.scene.num_envs,
            action_dim=cfg.policy_action_dim,
            device=cfg.device,
            max_episode_length=np.ceil(cfg.scene.max_episode_length_s / (cfg.sim.decimation * cfg.sim.dt)),
            autoreset=True,
            timestep=cfg.sim.decimation * cfg.sim.dt,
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

        # zmq init
        if cfg.publisher.enable:
            try:
                print("[INFO] Initializing PlotJuggler ZMQ publisher ...")
                self.pj_context = zmq.Context()
                self.pj_socket = self.pj_context.socket(zmq.PUB)
                pj_address = f"tcp://*:{cfg.publisher.port}"
                self.pj_socket.bind(pj_address)
                print(f"[INFO] PlotJuggler ZMQ Publisher bound to: {pj_address}")
            except Exception as e:
                print(f"[ERROR] Failed to initialize PlotJuggler ZMQ: {e}")
                self.pj_socket = None
                self.pj_context = None
        else:
            self.pj_socket = None
            self.pj_context = None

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
        self.contact_sensor: ContactSensor = self.scene.sensors["contact_sensor"]
        if self.scene_cfg.height_scanner.enable_height_scan:
            self.height_scanner: RayCaster = self.scene.sensors["height_scanner"]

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

        self.command_generator = VelocityWithControllerCommand(self.commands_cfg, self)
        self.reward_manager = MultiRewardManager(cfg.reward, self)
        self.reward_dim = cfg.reward_dim
        self.spec_config["reward_dim"] = self.reward_dim

        self.init_buffers()
        obs, state = self.compute_observations()
        self._observation_dim = obs.shape[1]
        self._state_dim = state.shape[1]
        self._add_env_mirror_spec()
        env_ids = torch.arange(self.num_envs, device=self.device)
        self.event_manager = EventManager(self.domain_rand_cfg.events, self)
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

        self.reset(env_ids)

    def __del__(self):
        if hasattr(self, "pj_socket") and self.pj_socket:
            print("[INFO] Closing PlotJuggler ZMQ socket.")
            self.pj_socket.close()
        if hasattr(self, "pj_context") and self.pj_context:
            print("[INFO] Terminating PlotJuggler ZMQ context.")
            self.pj_context.term()

    def _add_env_mirror_spec(self):
        # fmt: off
        self.spec_config["mirror_action"] = SymmetryDef(
            destination_indices=[6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 12, 13, 14, 22, 23, 24, 25, 26, 27, 28, 15, 16, 17, 18, 19, 20, 21, ],
            flipped_indices=[1, 2, 5, 7, 8, 11, 12, 13, 16, 17, 19, 21, 23, 24, 26, 28],
        )
        obs_mirror_indices = [
            0, 1, 2, 3, 4, 5, 6, 7, 8,
            15, 16, 17, 18, 19, 20, 9, 10, 11, 12, 13, 14, 21, 22, 23, 31, 32, 33, 34, 35, 36, 37, 24, 25, 26, 27, 28, 29, 30,
            44, 45, 46, 47, 48, 49, 38, 39, 40, 41, 42, 43, 50, 51, 52, 60, 61, 62, 63, 64, 65, 66, 53, 54, 55, 56, 57, 58, 59,
            73, 74, 75, 76, 77, 78, 67, 68, 69, 70, 71, 72, 79, 80, 81, 89, 90, 91, 92, 93, 94, 95, 82, 83, 84, 85, 86, 87, 88,
        ]
        obs_flipped_indices = [
            0, 2, 4, 7, 8,
            10, 11, 14, 16, 17, 20, 21, 22, 25, 26, 28, 30, 32, 33, 35, 37,
            39, 40, 43, 45, 46, 49, 50, 51, 54, 55, 57, 59, 61, 62, 64, 66,
            68, 69, 72, 74, 75, 78, 79, 80, 83, 84, 86, 88, 90, 91, 93, 95,
        ]
        obs_history_mirror_indices, obs_history_flipped_indices = self._create_history_symmetry(
            obs_mirror_indices,
            obs_flipped_indices,
            self.robot_cfg.actor_obs_history_length,
            int(self.observation_dim / self.robot_cfg.actor_obs_history_length),
        )
        self.spec_config["mirror_observation"] = SymmetryDef(
            destination_indices=obs_history_mirror_indices,
            flipped_indices=obs_history_flipped_indices,
        )
        state_mirror_indices = [
            0, 1, 2, 3, 4, 5, 6, 7, 8,
            15, 16, 17, 18, 19, 20, 9, 10, 11, 12, 13, 14, 21, 22, 23, 31, 32, 33, 34, 35, 36, 37, 24, 25, 26, 27, 28, 29, 30,
            44, 45, 46, 47, 48, 49, 38, 39, 40, 41, 42, 43, 50, 51, 52, 60, 61, 62, 63, 64, 65, 66, 53, 54, 55, 56, 57, 58, 59,
            73, 74, 75, 76, 77, 78, 67, 68, 69, 70, 71, 72, 79, 80, 81, 89, 90, 91, 92, 93, 94, 95, 82, 83, 84, 85, 86, 87, 88,
            96, 97, 98, 100, 99,
        ]
        state_flipped_indices = [
            0, 2, 4, 7, 8,
            10, 11, 14, 16, 17, 20, 21, 22, 25, 26, 28, 30, 32, 33, 35, 37,
            39, 40, 43, 45, 46, 49, 50, 51, 54, 55, 57, 59, 61, 62, 64, 66,
            68, 69, 72, 74, 75, 78, 79, 80, 83, 84, 86, 88, 90, 91, 93, 95,
            97,
        ]
        state_history_mirror_indices, state_history_flipped_indices = self._create_history_symmetry(
            state_mirror_indices,
            state_flipped_indices,
            self.robot_cfg.critic_obs_history_length,
            int(self.state_dim / self.robot_cfg.critic_obs_history_length),
        )
        self.spec_config["mirror_state"] = SymmetryDef(
            destination_indices=state_history_mirror_indices,
            flipped_indices=state_history_flipped_indices,
        )
        # fmt: on

    def _create_history_symmetry(
        self,
        single_dest_indices: Sequence[int],
        single_flipped_indices: Sequence[int],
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
        self.max_episode_length_s = self.scene_cfg.max_episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.step_dt)

        self.robot_action_dim = self.robot.data.default_joint_pos.shape[1]
        self.clip_actions = self.normalization_cfg.clip_actions
        self.clip_obs = self.normalization_cfg.clip_observations

        self.action_scale_dfs = torch.tensor(self.robot_cfg.action_scale, device=self.device, dtype=torch.float32)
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
        self.feet_cfg = SceneEntityCfg(name="contact_sensor", body_names=self.robot_cfg.feet_body_names)
        self.feet_cfg.resolve(self.scene)

        self.feet_body_ids, _ = self.robot.find_bodies(
            name_keys=["left_ankle_roll_link", "right_ankle_roll_link"],
            preserve_order=True,
        )

        self.obs_scales = self.normalization_cfg.obs_scales
        self.add_noise = self.noise_cfg.add_noise

        if (
            hasattr(self.scene_cfg, "randomize_initial_episode_count")
            and self.scene_cfg.randomize_initial_episode_count
        ):
            min_ratio, max_ratio = getattr(self.scene_cfg, "initial_episode_count_range", (0.0, 0.8))
            min_count = int(self.max_episode_length * min_ratio)
            max_count = int(self.max_episode_length * max_ratio)

            self.episode_length_buf = torch.randint(
                min_count,
                max_count + 1,
                (self.num_envs,),
                dtype=torch.long,
                device=self.device,
            )
            print(
                f"启用随机初始episode计数: 范围 {min_count}-{max_count} 步, "
                f"实际分布 {self.episode_length_buf.min().item()}-{self.episode_length_buf.max().item()} 步"
            )
        else:
            self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            print("使用默认初始episode计数: 0 步")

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
        if self.add_noise:
            actor_obs, _ = self.compute_current_observations()
            noise_vec = torch.zeros_like(actor_obs[0])
            noise_scales = self.noise_cfg.noise_scales
            noise_vec[:3] = noise_scales.ang_vel * self.obs_scales.ang_vel
            noise_vec[3:6] = noise_scales.projected_gravity * self.obs_scales.projected_gravity
            noise_vec[6:9] = 0
            noise_vec[9 : 9 + self.robot_action_dim] = noise_scales.joint_pos * self.obs_scales.joint_pos
            noise_vec[9 + self.robot_action_dim : 9 + self.robot_action_dim * 2] = (
                noise_scales.joint_vel * self.obs_scales.joint_vel
            )
            noise_vec[9 + self.robot_action_dim * 2 : 9 + self.robot_action_dim * 3] = 0.0
            self.noise_scale_vec = noise_vec

            if self.scene_cfg.height_scanner.enable_height_scan:
                height_scan = (
                    self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
                    - self.height_scanner.data.ray_hits_w[..., 2]
                    - self.normalization_cfg.height_scan_offset
                )
                height_scan_noise_vec = torch.zeros_like(height_scan[0])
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
                action * self.action_scale_dfs * self.obs_scales.actions,
            ],
            dim=-1,
        )

        root_lin_vel = robot.data.root_lin_vel_b
        feet_contact = (
            torch.max(
                torch.norm(net_contact_forces[:, :, self.feet_cfg.body_ids], dim=-1),
                dim=1,
            )[0]
            > 0.5
        )
        current_critic_obs = torch.cat(
            [current_actor_obs, root_lin_vel * self.obs_scales.lin_vel, feet_contact],
            dim=-1,
        )

        return current_actor_obs, current_critic_obs

    def compute_observations(self):
        current_actor_obs, current_critic_obs = self.compute_current_observations()
        if self.add_noise:
            current_actor_obs += (2 * torch.rand_like(current_actor_obs) - 1) * self.noise_scale_vec

        self.actor_obs_buffer.append(current_actor_obs)
        self.critic_obs_buffer.append(current_critic_obs)

        actor_obs = self.actor_obs_buffer.buffer.reshape(self.num_envs, -1)
        critic_obs = self.critic_obs_buffer.buffer.reshape(self.num_envs, -1)

        if self.scene_cfg.height_scanner.enable_height_scan:
            height_scan = (
                self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
                - self.height_scanner.data.ray_hits_w[..., 2]
                - self.normalization_cfg.height_scan_offset
            ) * self.obs_scales.height_scan
            critic_obs = torch.cat([critic_obs, height_scan], dim=-1)
            if self.add_noise:
                height_scan += (2 * torch.rand_like(height_scan) - 1) * self.height_scan_noise_vec
            actor_obs = torch.cat([actor_obs, height_scan], dim=-1)

        actor_obs = torch.clip(actor_obs, -self.clip_obs, self.clip_obs)
        critic_obs = torch.clip(critic_obs, -self.clip_obs, self.clip_obs)

        return actor_obs, critic_obs

    def _reset_internal(self, env_ids: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int64)

        if len(env_ids) == 0:
            actor_obs, critic_obs = self.compute_observations()
            return actor_obs, critic_obs, {}

        info = {"log": {}}
        if self.scene_cfg.terrain_generator is not None:
            if self.scene_cfg.terrain_generator.curriculum:
                terrain_levels = self.update_terrain_levels(env_ids)
                info["log"].update(terrain_levels)
        if self.commands_cfg.curriculum_flag:
            command_levels = self.update_command_levels(env_ids)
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
        self.actor_obs_buffer.reset(env_ids)
        self.critic_obs_buffer.reset(env_ids)
        self.action_buffer.reset(env_ids)
        self.episode_length_buf[env_ids] = 0

        self.scene.write_data_to_sim()
        self.sim.forward()

        actor_obs, critic_obs = self.compute_observations()

        self.metrics.update(info["log"])

        return actor_obs[env_ids], critic_obs[env_ids], info

    def _step_internal(self, actions: torch.Tensor) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, Any],
    ]:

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
        self.command_generator.compute(self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.terminated_buf, self.time_out_buf = self.check_reset()
        if self.reward_dim == 1:
            rewards = self.reward_manager.compute(self.step_dt)
        else:
            rewards = self.reward_manager.compute(self.step_dt, ["joint_pos_mimic"])

        obs, state = self.compute_observations()

        if self.pj_socket is not None:
            import json
            import time

            try:
                current_sim_time = time.time()
                data_payload = {
                    "timestamp": current_sim_time,
                }

                joint_pos_env0_dfs = self.robot.data.joint_pos[:, self.bfs_to_dfs_map][0].cpu().tolist()
                for i, pos in enumerate(joint_pos_env0_dfs):
                    data_payload[f"joint_{i}_pos"] = pos

                actions_env0_dfs = processed_actions[0, self.bfs_to_dfs_map].cpu().tolist()
                for i, act_val in enumerate(actions_env0_dfs):
                    data_payload[f"action_{i}"] = act_val

                self.pj_socket.send_string(json.dumps(data_payload))
            except Exception as e:
                print(f"[ERROR] Failed to send data to PlotJuggler: {e}")

        return (
            obs,
            state,
            rewards,
            self.terminated_buf.unsqueeze(-1),
            self.time_out_buf.unsqueeze(-1),
            info,
        )

    def check_reset(self):
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        terminated_buf = torch.any(
            torch.max(
                torch.norm(
                    net_contact_forces[:, :, self.termination_contact_cfg.body_ids],
                    dim=-1,
                ),
                dim=1,
            )[0]
            > 1.0,
            dim=1,
        )
        time_out_buf = self.episode_length_buf >= self.max_episode_length
        return terminated_buf, time_out_buf

    def update_terrain_levels(self, env_ids):
        distance = torch.norm(
            self.robot.data.root_pos_w[env_ids, :2] - self.scene.env_origins[env_ids, :2],
            dim=1,
        )
        move_up = distance > self.scene.terrain.cfg.terrain_generator.size[0] / 2
        move_down = (
            distance < torch.norm(self.command_generator.command[env_ids, :2], dim=1) * self.max_episode_length_s * 0.5
        )
        move_down *= ~move_up
        self.scene.terrain.update_env_origins(env_ids, move_up, move_down)
        extras = {"Curriculum/terrain_levels": torch.mean(self.scene.terrain.terrain_levels.float())}
        return extras

    def update_command_levels(self, env_ids):
        episode_sums = self.reward_manager._episode_sums["track_lin_vel_xy_yaw_frame_exp"]
        reward_term_cfg = self.reward_manager.get_term_cfg("track_lin_vel_xy_yaw_frame_exp")
        command_ranges = self.command_generator.cfg.ranges
        delta_range = torch.tensor([-0, 0.1], device=self.device)
        if not hasattr(self, "delta_lin_vel"):
            self.delta_lin_vel = torch.tensor(0.0, device=self.device)
        if torch.mean(episode_sums[env_ids]) / self.max_episode_length_s > 0.8 * reward_term_cfg.weight:
            lin_vel_x = torch.tensor(command_ranges.lin_vel_x, device=self.device)
            # lin_vel_y = torch.tensor(command_ranges.lin_vel_y, device=self.device)
            command_ranges.lin_vel_x = tuple(
                torch.clamp(
                    lin_vel_x + delta_range,
                    self.commands_cfg.curriculum_x[0],
                    self.commands_cfg.curriculum_x[1],
                ).tolist()
            )
            # command_ranges.lin_vel_y = tuple(torch.clamp(lin_vel_y + delta_range, self.commands_cfg.curriculum_y[0], self.commands_cfg.curriculum_y[1]).tolist())
            self.delta_lin_vel = torch.clamp(self.delta_lin_vel + delta_range[1], 0.0, 1.0)
        extras = {"Curriculum/lin_vel_x_max": command_ranges.lin_vel_x[1]}
        return extras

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
        action_normalization_shift = torch.zeros_like(action_normalization_scale)
        self.spec_config["action_denormalization"] = (
            action_normalization_scale,
            action_normalization_shift,
        )

        ang_vel = self.robot.data.root_ang_vel_b
        projected_gravity = self.robot.data.projected_gravity_b
        command = self.command_generator.command
        joint_pos = self.robot.data.joint_pos - self.robot.data.default_joint_pos
        joint_vel = self.robot.data.joint_vel - self.robot.data.default_joint_vel
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]
        cliped_actions = torch.clip(action, -self.clip_actions, self.clip_actions).to(self.device)
        joint_pos_target = (
            cliped_actions * self.action_scale_dfs + self.robot.data.default_joint_pos[0, self.bfs_to_dfs_map]
        )
        obs_denormalization_shift = torch.cat(
            [
                torch.zeros_like(ang_vel[0, :], device=self.device, dtype=torch.float),
                torch.zeros_like(projected_gravity[0, :], device=self.device, dtype=torch.float),
                torch.zeros_like(command[0, :], device=self.device, dtype=torch.float),
                self.robot.data.default_joint_pos[0, self.bfs_to_dfs_map],
                self.robot.data.default_joint_vel[0, self.bfs_to_dfs_map],
                torch.zeros_like(joint_pos_target[0, :], device=self.device, dtype=torch.float),
            ],
            dim=-1,
        )
        obs_denormalization_scale = torch.cat(
            [
                torch.ones_like(ang_vel[0, :]) / self.obs_scales.ang_vel,
                torch.ones_like(projected_gravity[0, :]) / self.obs_scales.projected_gravity,
                torch.ones_like(command[0, :]) / self.obs_scales.commands,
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
