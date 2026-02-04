from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg, patterns
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.terrains.terrain_importer_cfg import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

import CusLab.mdp as mdp
from CusLab.terrains import HeightMapTerrainImporter
from CusLab.utils.ray_caster import MyRayCasterCfg

if TYPE_CHECKING:
    pass


@configclass
class HeightScannerCfg:
    enable_height_scan: bool = False
    prim_body_name: str = MISSING
    resolution: float = 0.1
    size: tuple = (1.6, 1.0)
    debug_vis: bool = False
    drift_range: tuple = (0.0, 0.0)
    ray_cast_drift_range: dict[str, tuple[float, float]] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}
    order: Literal["xy", "yx"] = "xy"


@configclass
class TerrainHeightMapCfg:

    enable_terrain_heightmap: bool = False
    """Whether to enable height map scanning and computation. If False, no height map is built."""
    global_resolution: float = 0.02
    """Resolution for height map sampling in meters."""
    z_margin: float = 2.0
    """Vertical margin for raycasting."""
    compute_blurred: bool = False
    """Whether to compute blurred version of height map. Only effective when enable_height_scan=True."""
    blur_kernel_size: int = 5
    """Kernel size for blur (must be odd)."""
    use_uniform_kernel: bool = False
    """Whether to use uniform (all-ones) kernel for blurring. If False, uses Gaussian kernel."""
    blur_sigma: float = 1.0
    """Standard deviation for Gaussian blur. Only effective when use_uniform_kernel=False."""
    terrain_visualization_mode: Literal["none", "original", "blurred"] = "none"
    """Visualization mode: 'none' (no visualization), 'original' (show raw heightmap), 'blurred' (show blurred version)."""
    max_visualization_points: int = 9_500_000
    """Maximum number of points to visualize. Points will be sampled if total exceeds this limit."""
    sampling_strategy: Literal["random", "sequential"] = "random"
    """Sampling strategy when limiting points: 'random' (uniform distribution) or 'sequential' (consecutive points, may not cover full terrain)."""
    vis_sphere_radius: float = 0.02
    """Radius of visualization spheres."""
    vis_original_color: tuple[float, float, float] = (0.0, 1.0, 0.0)
    """RGB color for original height map (green by default)."""
    vis_blurred_color: tuple[float, float, float] = (0.0, 0.5, 1.0)
    """RGB color for blurred height map (cyan by default)."""
    local_height_patch_size: tuple[float, float] = (1.6, 1.2)
    """Size (length, width) of the local height patch in meters."""
    local_height_patch_resolution: float = 0.1
    """Sampling resolution of the local patch visualization."""
    visualize_local_patches: bool = False
    """Whether to visualize per-robot local height patches."""
    vis_local_patch_sphere_radius: float = 0.01
    """Marker radius for visualized patch samples."""
    visualize_global_mask: bool = False
    """Whether to visualize the persisted global height-scan mask."""
    vis_global_mask_sphere_radius: float = 0.01
    """Marker radius for masked-point visualization."""


@configclass
class BaseSceneCfg:
    # seed: int = 42
    max_episode_length_s: float = 20.0
    num_envs: int = 4096
    env_spacing: float = 2.5
    robot: ArticulationCfg = MISSING
    terrain_type: str = MISSING
    terrain_generator: TerrainGeneratorCfg | None = None
    max_init_terrain_level: int = 5
    objects: RigidObjectCfg | RigidObjectCollectionCfg | None = None
    height_scanner: HeightScannerCfg = HeightScannerCfg()
    terrain_heightmap: TerrainHeightMapCfg = TerrainHeightMapCfg()
    camera: CameraCfg = CameraCfg()


@configclass
class RobotCfg:
    actor_obs_history_length: int = 1
    critic_obs_history_length: int = 1
    action_scale: list = [0.25]
    terminate_contacts_body_names: list = []
    feet_body_names: list = []


@configclass
class ObsScalesCfg:
    lin_vel: float = 1.0
    ang_vel: float = 1.0
    projected_gravity: float = 1.0
    commands: float = 1.0
    joint_pos: float = 1.0
    joint_vel: float = 1.0
    actions: float = 1.0
    height_scan: float = 1.0
    image: float = 1.0


@configclass
class NormalizationCfg:
    obs_scales: ObsScalesCfg = ObsScalesCfg()
    clip_observations: float = 100.0
    clip_actions: float = 100.0


@configclass
class CommandRangesCfg:
    lin_vel_x: tuple = (-0.5, 1.0)
    lin_vel_y: tuple = (-0.5, 0.5)
    ang_vel_z: tuple = (-1.0, 1.0)
    heading: tuple = (-3.14, 3.14)
    base_height: tuple = (0.3, 0.5)
    ang_pitch: tuple = (-0.5, 0.5)
    ang_roll: tuple = (-0.5, 0.5)


@configclass
class CommandsCfg:
    resampling_time_range: tuple = (10.0, 10.0)
    rel_standing_envs: float = 0.2
    rel_heading_envs: float = 1.0
    heading_command: bool = True
    heading_control_stiffness: float = 0.5
    debug_vis: bool = True
    ranges: CommandRangesCfg = CommandRangesCfg()
    controller_type: Literal["keyboard", "joystick", "generator"] | None = None
    curriculum_flag: bool = False
    curriculum_x: tuple = (-0.3, 2.0)
    curriculum_y: tuple = (-0.5, 0.5)


@configclass
class NoiseScalesCfg:
    ang_vel: float = 0.2
    projected_gravity: float = 0.05
    joint_pos: float = 0.01
    joint_vel: float = 1.5
    height_scan: float = 0.1
    image: float = 0.1


@configclass
class NoiseCfg:
    add_noise: bool = True
    noise_scales: NoiseScalesCfg = NoiseScalesCfg()
    height_scan_blind_ratio: float = 0.0
    """Proportion of environments forced into blind local height observations when height-map masking refreshes."""


@configclass
class EventCfg:
    # startup
    randomize_rigid_body_material = EventTerm(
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
    )
    randomize_rigid_body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(name="robot", body_names=MISSING),
            "mass_distribution_params": (-5.0, 5.0),
            "operation": "add",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )
    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(name="robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    randomize_joint_parameters = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(name="robot", joint_names=".*"),
            "friction_distribution_params": (0.0, 1.0),
            "armature_distribution_params": None,
            "lower_limit_distribution_params": None,
            "upper_limit_distribution_params": None,
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    # reset
    apply_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
        },
    )
    reset_root_state_uniform = EventTerm(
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
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    reset_joints_by_scale = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    push_by_setting_velocity = EventTerm(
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
    )
    add_joint_default_pos = None
    randomize_rigid_body_com = None


@configclass
class ActionDelayCfg:
    enable: bool = False
    params: dict = {"max_delay": 5, "min_delay": 0}


@configclass
class DomainRandCfg:
    events: EventCfg = EventCfg()
    action_delay: ActionDelayCfg = ActionDelayCfg()


@configclass
class PhysxCfg:
    gpu_max_rigid_patch_count: int = 10 * 2**15
    gpu_collision_stack_size: int = 2**26


@configclass
class SimCfg:
    dt: float = 0.005
    decimation: int = 4
    physx: PhysxCfg = PhysxCfg()


@configclass
class PlotjugglerCfg:
    enable: bool = False
    port: int = 5555


@configclass
class SceneCfg(InteractiveSceneCfg):
    def __init__(self, config: "BaseSceneCfg", physics_dt, step_dt):
        super().__init__(num_envs=config.num_envs, env_spacing=config.env_spacing)

        self.terrain = TerrainImporterCfg(
            class_type=HeightMapTerrainImporter,
            prim_path="/World/ground",
            terrain_type=config.terrain_type,
            terrain_generator=config.terrain_generator,
            max_init_terrain_level=config.max_init_terrain_level,
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            visual_material=sim_utils.MdlFileCfg(
                mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
                project_uvw=True,
                texture_scale=(0.25, 0.25),
            ),
            debug_vis=False,
        )

        self.robot: ArticulationCfg = config.robot.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.contact_sensor = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*",
            history_length=3,
            track_air_time=True,
            update_period=physics_dt,
        )

        self.sky_light = AssetBaseCfg(
            prim_path="/World/skyLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=750.0,
                texture_file=(
                    f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr"
                ),
            ),
        )

        if config.height_scanner is not None:
            if config.height_scanner.enable_height_scan:
                self.height_scanner = MyRayCasterCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + config.height_scanner.prim_body_name,
                    offset=MyRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
                    attach_yaw_only=True,
                    pattern_cfg=patterns.GridPatternCfg(
                        resolution=config.height_scanner.resolution,
                        size=config.height_scanner.size,
                        ordering=config.height_scanner.order,
                    ),
                    debug_vis=config.height_scanner.debug_vis,
                    mesh_prim_paths=["/World/ground"],
                    update_period=step_dt,
                    drift_range=config.height_scanner.drift_range,
                    ray_cast_drift_range=config.height_scanner.ray_cast_drift_range,
                )

        if hasattr(config, "camera") and config.camera is not None:
            self.camera = config.camera

        if hasattr(config, "objects") and config.objects is not None:
            self.objects = config.objects
