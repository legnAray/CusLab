# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Configuration classes defining the different terrains available. Each configuration class must
inherit from ``isaaclab.terrains.terrains_cfg.TerrainConfig`` and define the following attributes:

- ``name``: Name of the terrain. This is used for the prim name in the USD stage.
- ``function``: Function to generate the terrain. This function must take as input the terrain difficulty
  and the configuration parameters and return a `tuple with the `trimesh`` mesh object and terrain origin.
"""

import isaaclab.terrains as isaac_terrain
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg

from CusLab.terrains import hf_terrains, trimesh_terrains

RandomUniform_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=False,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "random_rough": isaac_terrain.HfRandomUniformTerrainCfg(
            proportion=0.2,
            noise_range=(-0.02, 0.04),
            noise_step=0.02,
            border_width=0.25,
        )
    },
)

FractalPerlin_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=False,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    seed=42,
    sub_terrains={
        "perlin_rough": hf_terrains.HfFractalPerlinTerrainCfg(
            proportion=0.2,
            border_width=0.25,
        ),
    },
)

ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=False,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    seed=42,
    sub_terrains={
        "perlin_rough": hf_terrains.HfFractalPerlinTerrainCfg(
            proportion=0.25,
            border_width=0.25,
        ),
        "uniform_rough": isaac_terrain.HfRandomUniformTerrainCfg(
            proportion=0.5,
            noise_range=(-0.02, 0.04),
            noise_step=0.02,
            border_width=0.25,
        ),
        "random_grids": isaac_terrain.MeshRandomGridTerrainCfg(
            proportion=0.25,
            grid_width=0.45,
            grid_height_range=(0.05, 0.15),
            platform_width=2.0,
        ),
        "ivert_pyramid_slopes": isaac_terrain.HfPyramidSlopedTerrainCfg(
            proportion=0.25,
            slope_range=(0.1, 0.4),
            platform_width=2.0,
            inverted=True,
        ),
    },
)

STAIRS_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=False,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    seed=42,
    sub_terrains={
        "invert_pyramid_stairs": isaac_terrain.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.05, 0.23),
            step_width=0.28,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
    },
)

HARD_MIXED_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(10.0, 10.0),
    border_width=20.0,
    num_rows=10,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    seed=42,
    sub_terrains={
        "rand_width_stair1": trimesh_terrains.RandomWidthInvertMeshPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.03, 0.30),
            step_width=(0.2, 1.5),
            platform_width=1.5,
            border_width=0.5,
            holes=False,
        ),
        "perlin_rough": hf_terrains.HfFractalPerlinTerrainCfg(
            proportion=0.1,
            border_width=0.25,
        ),
        "isaac_rough": isaac_terrain.HfRandomUniformTerrainCfg(
            proportion=0.1,
            noise_range=(-0.02, 0.04),
            noise_step=0.02,
            border_width=0.25,
        ),
        "random_grids": isaac_terrain.MeshRandomGridTerrainCfg(
            proportion=0.1,
            grid_width=0.45,
            grid_height_range=(0.05, 0.15),
            platform_width=2.0,
        ),
        "ivert_pyramid_slopes": isaac_terrain.HfPyramidSlopedTerrainCfg(
            proportion=0.1,
            slope_range=(0.1, 0.4),
            platform_width=2.0,
            inverted=True,
        ),
        "pyramid_stairs": isaac_terrain.MeshPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.05, 0.23),
            step_width=0.25,
            platform_width=2.0,
            border_width=0.5,
            holes=False,
        ),
        "sigle_stairs": isaac_terrain.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.03, 0.30),
            step_width=2.0,
            platform_width=2.0,
            border_width=0.5,
            holes=False,
        ),
        "rand_width_stair2": trimesh_terrains.RandomWidthInvertMeshPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.03, 0.30),
            step_width=(0.1, 0.8),
            platform_width=1.5,
            border_width=0.5,
            holes=False,
        ),
    },
)

SIMPLE_MIXED_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(10.0, 10.0),
    border_width=20.0,
    num_rows=10,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    seed=42,
    sub_terrains={
        "rand_width_stair1": trimesh_terrains.RandomWidthInvertMeshPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.03, 0.18),
            step_width=(0.3, 1.5),
            platform_width=1.5,
            border_width=0.5,
            holes=False,
        ),
        "perlin_rough": hf_terrains.HfFractalPerlinTerrainCfg(
            proportion=0.1,
            border_width=0.25,
        ),
        "isaac_rough": isaac_terrain.HfRandomUniformTerrainCfg(
            proportion=0.1,
            noise_range=(-0.02, 0.04),
            noise_step=0.02,
            border_width=0.25,
        ),
        "random_grids": isaac_terrain.MeshRandomGridTerrainCfg(
            proportion=0.1,
            grid_width=0.45,
            grid_height_range=(0.05, 0.18),
            platform_width=2.0,
        ),
        "ivert_pyramid_slopes": isaac_terrain.HfPyramidSlopedTerrainCfg(
            proportion=0.1,
            slope_range=(0.1, 0.4),
            platform_width=2.0,
            inverted=True,
        ),
        "pyramid_stairs": isaac_terrain.MeshPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.05, 0.18),
            step_width=0.25,
            platform_width=2.0,
            border_width=0.5,
            holes=False,
        ),
        "sigle_stairs": isaac_terrain.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.03, 0.18),
            step_width=2.0,
            platform_width=2.0,
            border_width=0.5,
            holes=False,
        ),
        "rand_width_stair2": trimesh_terrains.RandomWidthInvertMeshPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.03, 0.18),
            step_width=(0.3, 0.6),
            platform_width=1.5,
            border_width=0.5,
            holes=False,
        ),
    },
)

TEST_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(10.0, 10.0),
    border_width=20.0,
    num_rows=20,
    num_cols=6,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    seed=42,
    sub_terrains={
        "rand_width_stair": trimesh_terrains.RandomWidthInvertMeshPyramidStairsTerrainCfg(
            proportion=0.5,
            step_height_range=(0.05, 0.23),
            step_width=(0.2, 1.0),
            platform_width=2.0,
            border_width=0.5,
            holes=False,
        ),
    },
)
