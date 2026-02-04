from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.utils import configclass

import CusLab.mdp as mdp
from CusLab.assets.configs.unitree_g1 import G1_29DOF_30_CFG
from CusLab.envs.base_config import (
    ActionDelayCfg,
    BaseSceneCfg,
    CommandRangesCfg,
    CommandsCfg,
    DomainRandCfg,
    EventCfg,
    HeightScannerCfg,
    NoiseCfg,
    NoiseScalesCfg,
    NormalizationCfg,
    ObsScalesCfg,
    PhysxCfg,
    PlotjugglerCfg,
    RobotCfg,
    SimCfg,
)


@configclass
class G1RewardCfg:
    # task tracking
    track_lin_vel_xy_avg = RewTerm(func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=2.0, params={"std": 0.5})
    track_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp, weight=1.0, params={"std": 0.5})
    # stability
    # lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)  # Affects training.
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    stand_still_without_cmd = RewTerm(
        func=mdp.stand_still_without_cmd,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg(name="robot", body_names=".*")},
    )
    # energy
    energy = RewTerm(func=mdp.energy, weight=-1e-5)
    # smoothness
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-5e-8)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)  # Affects training.
    action_smoothness = RewTerm(func=mdp.action_smoothness_l2, weight=-0.05)
    # contact control
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(name="contact_sensor", body_names="(?!.*ankle.*).*"),
            "threshold": 1.0,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(name="contact_sensor", body_names=".*ankle_roll.*"),
            "asset_cfg": SceneEntityCfg(name="robot", body_names=".*_ankle_roll.*"),
        },
    )
    feet_force = RewTerm(
        func=mdp.contact_force,
        weight=-3e-3,
        params={
            "sensor_cfg": SceneEntityCfg(name="contact_sensor", body_names=".*ankle_roll.*"),
            "threshold": 500,
            "max_reward": 400,
        },
    )
    feet_too_near = RewTerm(
        func=mdp.feet_too_near_humanoid,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg(name="robot", body_names=[".*ankle_roll.*"]),
            "threshold": 0.15,
        },
    )
    feet_y_distance = RewTerm(func=mdp.feet_y_distance, weight=-2.0)
    fly = RewTerm(
        func=mdp.fly,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(name="contact_sensor", body_names=".*ankle_roll.*"),
            "threshold": 1.0,
        },
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.5,
        params={
            "sensor_cfg": SceneEntityCfg(name="contact_sensor", body_names=".*ankle_roll.*"),
            "threshold": 0.5,
        },
    )
    # joint constraint
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0)
    joint_deviation = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_hip_yaw.*",
                    ".*_hip_roll.*",
                    ".*waist.*",
                    ".*_shoulder_yaw.*",
                    ".*_shoulder_pitch.*",
                    ".*_elbow.*",
                    ".*_wrist.*",
                ],
            )
        },
    )
    waist_deviation = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "waist_roll_joint",
                    "waist_pitch_joint",
                ],
            )
        },
    )
    joint_deviation_arms_roll = RewTerm(
        func=mdp.joint_deviation_l1_spec,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "left_shoulder_roll_joint",
                    "right_shoulder_roll_joint",
                ],
                preserve_order=True,
            ),
            "limit": [0.25, -0.25],
        },
    )
    joint_deviation_ankle = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg(name="robot", joint_names=[".*_ankle.*"])},
    )

    # termination
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    stay_alive = RewTerm(func=mdp.is_alive, weight=0.1)


import os
from dataclasses import MISSING


@configclass
class G1Joints:
    bfs_order: list = MISSING
    dfs_order: list = [
        "left_hip_pitch_joint",  # 0
        "left_hip_roll_joint",  # 1
        "left_hip_yaw_joint",  # 2
        "left_knee_joint",  # 3
        "left_ankle_pitch_joint",  # 4
        "left_ankle_roll_joint",  # 5
        "right_hip_pitch_joint",  # 6
        "right_hip_roll_joint",  # 7
        "right_hip_yaw_joint",  # 8
        "right_knee_joint",  # 9
        "right_ankle_pitch_joint",  # 10
        "right_ankle_roll_joint",  # 11
        "waist_yaw_joint",  # 12
        "waist_roll_joint",  # 13
        "waist_pitch_joint",  # 14
        "left_shoulder_pitch_joint",  # 15
        "left_shoulder_roll_joint",  # 16
        "left_shoulder_yaw_joint",  # 17
        "left_elbow_joint",  # 18
        "left_wrist_roll_joint",  # 19
        "left_wrist_pitch_joint",  # 20
        "left_wrist_yaw_joint",  # 21
        "right_shoulder_pitch_joint",  # 22
        "right_shoulder_roll_joint",  # 23
        "right_shoulder_yaw_joint",  # 24
        "right_elbow_joint",  # 25
        "right_wrist_roll_joint",  # 26
        "right_wrist_pitch_joint",  # 27
        "right_wrist_yaw_joint",  # 28
    ]


@configclass
class G1BaseEnvCfg:
    device: str = f"cuda:{os.environ['LOCAL_RANK']}" if "LOCAL_RANK" in os.environ else "cuda:0"
    sim: SimCfg = SimCfg(dt=0.005, decimation=4, physx=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))
    policy_action_dim: int = 29
    robotjoints: G1Joints = G1Joints()
    reward_dim: int = 1
    publisher: PlotjugglerCfg = PlotjugglerCfg(enable=False, port=5555)
    scene: BaseSceneCfg = BaseSceneCfg(
        max_episode_length_s=20.0,
        num_envs=4096,
        env_spacing=2.5,
        robot=G1_29DOF_30_CFG,
        terrain_type="plane",  # "plane" or "generator"
        terrain_generator=None,
        max_init_terrain_level=5,
        height_scanner=HeightScannerCfg(
            enable_height_scan=False,
            prim_body_name="torso_link",
            resolution=0.1,
            size=(1.6, 1.2),
            debug_vis=True,
            drift_range=(0.0, 0.0),
            ray_cast_drift_range={"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
            order="yx",
        ),
        camera=None,
    )
    robot: RobotCfg = RobotCfg(
        actor_obs_history_length=1,
        critic_obs_history_length=1,
        action_scale=[0.25] * 29,
        terminate_contacts_body_names=[
            "torso_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
        ],
        feet_body_names=[".*ankle_roll.*"],
    )
    reward = G1RewardCfg()
    commands: CommandsCfg = CommandsCfg(
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.2,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=CommandRangesCfg(
            lin_vel_x=(-1.0, 1.5),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-1.5, 1.5),
            heading=(-3.14, 3.14),
        ),
        curriculum_flag=False,
        curriculum_x=(-0.3, 3.0),
        curriculum_y=(-0.3, 0.3),
        controller_type=None,
    )
    normalization: NormalizationCfg = NormalizationCfg(
        obs_scales=ObsScalesCfg(
            lin_vel=1.0,
            ang_vel=1.0,
            projected_gravity=1.0,
            commands=1.0,
            joint_pos=1.0,
            joint_vel=1.0,
            actions=1.0,
            height_scan=1.0,
        ),
        clip_observations=100.0,
    )
    noise: NoiseCfg = NoiseCfg(
        add_noise=True,
        noise_scales=NoiseScalesCfg(
            ang_vel=0.2,
            projected_gravity=0.05,
            joint_pos=0.01,
            joint_vel=1.5,
            height_scan=0.1,
        ),
    )
    domain_rand: DomainRandCfg = DomainRandCfg(
        events=EventCfg(
            randomize_rigid_body_material=EventTerm(
                func=mdp.randomize_rigid_body_material,
                mode="startup",
                params={
                    "static_friction_range": (0.6, 1.0),
                    "dynamic_friction_range": (0.4, 0.8),
                    "restitution_range": (0.0, 0.005),
                    "num_buckets": 64,
                    "asset_cfg": SceneEntityCfg(name="robot", body_names=".*"),
                    "make_consistent": False,
                },
            ),
            randomize_rigid_body_mass=EventTerm(
                func=mdp.randomize_rigid_body_mass,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg(name="robot", body_names=[".*torso.*"]),
                    "mass_distribution_params": (-5.0, 5.0),
                    "operation": "add",
                    "distribution": "uniform",
                    "recompute_inertia": True,
                },
            ),
            randomize_actuator_gains=EventTerm(
                func=mdp.randomize_actuator_gains,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg(name="robot", joint_names=".*"),
                    "stiffness_distribution_params": (0.8, 1.2),
                    "damping_distribution_params": (0.8, 1.2),
                    "operation": "scale",
                    "distribution": "uniform",
                },
            ),
            randomize_joint_parameters=EventTerm(
                func=mdp.randomize_joint_parameters,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg(name="robot", joint_names=".*"),
                    "friction_distribution_params": (0.6, 1.2),
                    "armature_distribution_params": None,
                    "lower_limit_distribution_params": None,
                    "upper_limit_distribution_params": None,
                    "operation": "scale",
                    "distribution": "uniform",
                },
            ),
            apply_external_force_torque=None,
            reset_root_state_uniform=EventTerm(
                func=mdp.reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": {
                        "x": (-0.5, 0.5),
                        "y": (-0.5, 0.5),
                        "yaw": (-3.14, 3.14),
                    },
                    "velocity_range": {
                        "x": (-0.5, 0.5),
                        "y": (-0.5, 0.5),
                        "z": (-0.5, 0.5),
                        "roll": (-0.5, 0.5),
                        "pitch": (-0.5, 0.5),
                        "yaw": (-0.5, 0.5),
                    },
                },
            ),
            reset_joints_by_scale=EventTerm(
                func=mdp.reset_joints_by_scale,
                mode="reset",
                params={
                    "position_range": (0.5, 1.5),
                    "velocity_range": (0.0, 0.0),
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            push_by_setting_velocity=EventTerm(
                func=mdp.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(10.0, 15.0),
                params={
                    "velocity_range": {
                        "x": (-1.0, 1.0),
                        "y": (-1.0, 1.0),
                    },
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
        ),
        action_delay=ActionDelayCfg(enable=False, params={"max_delay": 3, "min_delay": 0}),
    )

    def __post_init__(self):
        pass
