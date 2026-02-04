import os
from dataclasses import MISSING

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.utils import configclass

import CusLab.mdp as mdp
from CusLab.assets.configs.unitree_g1 import G1_CYLINDER_CFG
from CusLab.envs.base_config import (
    ActionDelayCfg,
    BaseSceneCfg,
    DomainRandCfg,
    EventCfg,
    NoiseCfg,
    NoiseScalesCfg,
    NormalizationCfg,
    ObsScalesCfg,
    PhysxCfg,
    PlotjugglerCfg,
    RobotCfg,
    SimCfg,
)

from . import mimic_mdp
from .mimic_command import MotionCommandCfg

VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}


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
class G1TrackingRewardCfg:
    motion_global_anchor_pos = RewTerm(
        func=mimic_mdp.motion_global_anchor_position_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_global_anchor_ori = RewTerm(
        func=mimic_mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_pos = RewTerm(
        func=mimic_mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_body_ori = RewTerm(
        func=mimic_mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_lin_vel = RewTerm(
        func=mimic_mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0},
    )
    motion_body_ang_vel = RewTerm(
        func=mimic_mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-1)
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_sensor",
                body_names=[
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )


@configclass
class TrackingTerminationCfg:
    anchor_pos_z_threshold: float = 0.25
    anchor_ori_threshold: float = 0.8
    body_pos_z_threshold: float = 0.25
    body_names: list[str] = [
        "left_ankle_roll_link",
        "right_ankle_roll_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
    ]


@configclass
class G1BydmimicEnvCfg:
    device: str = f"cuda:{os.environ['LOCAL_RANK']}" if "LOCAL_RANK" in os.environ else "cuda:0"
    sim: SimCfg = SimCfg(dt=0.005, decimation=4, physx=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))
    policy_action_dim: int = 29
    robotjoints: G1Joints = G1Joints()
    reward_dim: int = 1
    publisher: PlotjugglerCfg = PlotjugglerCfg(enable=False, port=5555)
    scene: BaseSceneCfg = BaseSceneCfg(
        max_episode_length_s=10.0,
        num_envs=4096,
        env_spacing=2.5,
        robot=G1_CYLINDER_CFG,
        terrain_type="plane",  # "plane" or "generator"
        # terrain_generator=FractalPerlin_TERRAINS_CFG,
        # max_init_terrain_level=5,
        height_scanner=None,
        camera=None,
    )
    robot: RobotCfg = RobotCfg(
        actor_obs_history_length=1,
        critic_obs_history_length=1,
        action_scale=[0.25] * 29,
    )
    reward = G1TrackingRewardCfg()
    terminations: TrackingTerminationCfg = TrackingTerminationCfg()
    commands: MotionCommandCfg = MotionCommandCfg(
        asset_name="robot",
        motion_file="CusLab/envs/g1/g1_bydmimic/datasets/G1_gangnam_style_V01.bvh_60hz.npz",
        anchor_body_name="torso_link",
        body_names=[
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
        ],
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
    )
    normalization: NormalizationCfg = NormalizationCfg(
        obs_scales=ObsScalesCfg(
            lin_vel=1.0,
            ang_vel=1.0,
            commands=1.0,
            joint_pos=1.0,
            joint_vel=1.0,
            actions=1.0,
        ),
        clip_observations=100.0,
    )
    noise: NoiseCfg = NoiseCfg(
        add_noise=True,
        noise_scales=NoiseScalesCfg(),
    )
    domain_rand: DomainRandCfg = DomainRandCfg(
        events=EventCfg(
            randomize_rigid_body_material=EventTerm(
                func=mdp.randomize_rigid_body_material,
                mode="startup",
                params={
                    "static_friction_range": (0.3, 1.6),
                    "dynamic_friction_range": (0.3, 1.2),
                    "restitution_range": (0.0, 0.5),
                    "num_buckets": 64,
                    "asset_cfg": SceneEntityCfg(name="robot", body_names=".*"),
                    "make_consistent": False,
                },
            ),
            randomize_rigid_body_mass=None,
            add_joint_default_pos=EventTerm(
                func=mimic_mdp.randomize_joint_default_pos,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
                    "pos_distribution_params": (-0.01, 0.01),
                    "operation": "add",
                },
            ),
            randomize_rigid_body_com=EventTerm(
                func=mimic_mdp.randomize_rigid_body_com,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                    "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
                },
            ),
            randomize_actuator_gains=None,
            randomize_joint_parameters=None,
            apply_external_force_torque=None,
            reset_root_state_uniform=None,
            reset_joints_by_scale=None,
            push_by_setting_velocity=EventTerm(
                func=mdp.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(1.0, 3.0),
                params={"velocity_range": VELOCITY_RANGE},
            ),
        ),
        action_delay=ActionDelayCfg(enable=False, params={"max_delay": 3, "min_delay": 0}),
    )

    def __post_init__(self):
        pass
