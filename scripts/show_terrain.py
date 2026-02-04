import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="show terrain with terrains_cfg.")

parser.add_argument("--terrain", type=str, default="ROUGH_TERRAINS", help="The terrain to the show.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import importlib

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.terrains.terrain_importer_cfg import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

from CusLab.envs.base_config import BaseSceneCfg
from CusLab.terrains.terrain_generator_cfg import TerrainGeneratorCfg


@configclass
class SceneCfg(InteractiveSceneCfg):
    def __init__(self, config: BaseSceneCfg):
        super().__init__(num_envs=config.num_envs, env_spacing=config.env_spacing)

        self.terrain = TerrainImporterCfg(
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
            visual_material=(
                sim_utils.MdlFileCfg(
                    mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
                    project_uvw=True,
                    texture_scale=(0.25, 0.25),
                )
                if not (
                    hasattr(config.terrain_generator, "color_scheme")
                    and config.terrain_generator.color_scheme is not None
                )
                else None
            ),
            debug_vis=False,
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


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    # Define simulation stepping
    sim_dt = sim.get_physics_dt()
    # Simulation loop
    while simulation_app.is_running():
        # -- write data to sim
        # scene.write_data_to_sim()
        # Perform step
        sim.step()
        # Update buffers
        scene.update(sim_dt)


def main():
    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view((2.5, 0.0, 4.0), (0.0, 0.0, 2.0))

    # Design scene
    if args_cli.terrain[-4:] == "_CFG":
        terrain_name = args_cli.terrain
    else:
        terrain_name = f"{args_cli.terrain}_CFG"
    print("\033[34m[INFO] Terrain selected: ", terrain_name, "\033[0m")

    terrain_module = importlib.import_module(f"CusLab.terrains")
    terrain_cfg: TerrainGeneratorCfg = getattr(terrain_module, terrain_name)
    # terrain_cfg.curriculum = True
    scene_cfg = SceneCfg(
        config=BaseSceneCfg(
            terrain_type="generator",
            terrain_generator=terrain_cfg,
        )
    )
    scene = InteractiveScene(scene_cfg)

    # Play the simulator
    sim.reset()
    # Run the simulator
    print("\033[32m[INFO] Terrain Setup complete \033[0m")

    # from isaacsim.core.utils.stage import get_current_stage # type: ignore
    # from pxr import UsdGeom # type: ignore
    # import trimesh
    # import numpy as np
    #
    # stage = get_current_stage()
    # mesh_prim = stage.GetPrimAtPath("/World/ground/terrain/mesh")
    # # check it is valid
    # assert mesh_prim.IsValid()
    # print(f"\033[32m[INFO] Terrain mesh prim type: {mesh_prim.GetTypeName()} \033[0m")
    #
    # if mesh_prim.GetTypeName() == "Mesh":
    #     # cast into UsdGeomMesh
    #     mesh_prim = UsdGeom.Mesh(mesh_prim)
    #     # store the mesh
    #     vertices = np.asarray(mesh_prim.GetPointsAttr().Get())
    #     faces = np.asarray(mesh_prim.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    #     print(trimesh.Trimesh(vertices=vertices, faces=faces))
    # else:
    #     print("\033[33m[WARNING] The terrain mesh prim is not of type 'Mesh'.\033[0m")

    run_simulator(sim, scene)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
