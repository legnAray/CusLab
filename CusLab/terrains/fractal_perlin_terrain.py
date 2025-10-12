import noise
import numpy as np
from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass


@height_field_to_mesh
def fractal_perlin_terrain(difficulty: float, cfg: "HfFractalPerlinTerrainCfg") -> np.ndarray:
    if cfg.border_width * 2 >= cfg.size[0] or cfg.border_width * 2 >= cfg.size[1]:
        raise ValueError(f"Border width {cfg.border_width} is too large for terrain size {cfg.size}.")

    total_width_px = int(cfg.size[0] / cfg.horizontal_scale)
    total_length_px = int(cfg.size[1] / cfg.horizontal_scale)

    terrain_width_m = cfg.size[0] - 2 * cfg.border_width
    terrain_length_m = cfg.size[1] - 2 * cfg.border_width
    terrain_width_px = int(terrain_width_m / cfg.horizontal_scale)
    terrain_length_px = int(terrain_length_m / cfg.horizontal_scale)
    effective_octaves = cfg.octaves + int(difficulty * 3)
    effective_persistence = cfg.persistence + difficulty * 0.15

    inner_terrain = np.zeros((terrain_width_px, terrain_length_px))
    for x in range(terrain_width_px):
        for y in range(terrain_length_px):
            inner_terrain[x, y] = noise.pnoise2(
                x * cfg.horizontal_scale / cfg.base_scale,
                y * cfg.horizontal_scale / cfg.base_scale,
                octaves=effective_octaves,
                persistence=effective_persistence,
                lacunarity=cfg.lacunarity,
                base=cfg.seed,
            )

    min_val, max_val = inner_terrain.min(), inner_terrain.max()
    if max_val > min_val:
        inner_terrain_normalized = (inner_terrain - min_val) / (max_val - min_val)
    else:
        inner_terrain_normalized = np.zeros_like(inner_terrain)

    min_h, max_h = cfg.height_range
    inner_terrain_physical = inner_terrain_normalized * (max_h - min_h) + min_h

    blend_pixels = int(cfg.blend_distance / cfg.horizontal_scale)
    if blend_pixels > 0:
        x_blend = np.clip(np.linspace(0, 1, blend_pixels), 0, 1)
        blend_mask = np.ones((terrain_width_px, terrain_length_px))
        blend_mask[:blend_pixels, :] *= x_blend[:, np.newaxis]
        blend_mask[-blend_pixels:, :] *= np.flip(x_blend)[:, np.newaxis]
        blend_mask[:, :blend_pixels] *= x_blend[np.newaxis, :]
        blend_mask[:, -blend_pixels:] *= np.flip(x_blend)[np.newaxis, :]
        border_height_for_blend = min_h
        inner_terrain_physical = inner_terrain_physical * blend_mask + border_height_for_blend * (1 - blend_mask)

    border_height = float(min_h)
    full_terrain_physical = np.full((total_width_px, total_length_px), fill_value=border_height)

    border_px_x = (total_width_px - terrain_width_px) // 2
    border_px_y = (total_length_px - terrain_length_px) // 2

    full_terrain_physical[
        border_px_x : border_px_x + terrain_width_px,
        border_px_y : border_px_y + terrain_length_px,
    ] = inner_terrain_physical

    world_discrete_height = full_terrain_physical / cfg.vertical_scale
    return np.rint(world_discrete_height).astype(np.int16)


@configclass
class HfFractalPerlinTerrainCfg(HfTerrainBaseCfg):

    function = fractal_perlin_terrain

    base_scale: float = 2
    octaves: int = 6
    persistence: float = 0.5
    lacunarity: float = 2.0
    height_range: tuple[float, float] = (0.0, 0.2)
    seed: int = 42
    blend_distance: float = 0.5
