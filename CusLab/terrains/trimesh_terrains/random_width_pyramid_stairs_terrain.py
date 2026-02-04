from __future__ import annotations

from dataclasses import MISSING

from isaaclab.terrains.trimesh.utils import *  # noqa: F401, F403
from isaaclab.utils import configclass


def random_width_inverted_pyramid_stairs_terrain(
    difficulty: float, cfg: RandomWidthInvertMeshPyramidStairsTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a terrain with a inverted pyramid stair pattern with randomized step widths."""
    # 1. Parse terrain size configuration.
    terrain_size = (cfg.size[0] - 2 * cfg.border_width, cfg.size[1] - 2 * cfg.border_width)
    step_height = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])

    # 2. Pre-calculate the width of each step.
    # Build the width list first to determine num_steps and total_height.
    step_widths = []

    # Determine the maximum usable half-width (edge to center platform).
    # Use the smaller of x/y to ensure stairs stay within the platform.
    max_traversable_dist = (min(terrain_size) - cfg.platform_width) / 2.0

    current_dist = 0.0

    # Check whether width is a random range.
    is_random_width = isinstance(cfg.step_width, (tuple, list, np.ndarray))

    if is_random_width:
        w_min, w_max = cfg.step_width[0], cfg.step_width[1]
        while True:
            # Sample a random width.
            w = np.random.uniform(w_min, w_max)
            # Stop if adding this step would encroach on the center platform.
            if current_dist + w > max_traversable_dist:
                break
            step_widths.append(w)
            current_dist += w
    else:
        # Fixed-width logic (preserve previous behavior).
        fixed_w = cfg.step_width
        num_steps_x = int(max_traversable_dist / fixed_w)  # Simplified from per-axis calc; min is similar.
        # Original logic: (size - platform) // (2 * width)
        # Generate a fixed-width list for consistency.
        num_calculated = int((min(terrain_size) - cfg.platform_width) // (2 * fixed_w))
        step_widths = [fixed_w] * num_calculated

    num_steps = len(step_widths)
    total_height = (num_steps + 1) * step_height

    # initialize list of meshes
    meshes_list = list()

    # generate the border if needed
    if cfg.border_width > 0.0 and not cfg.holes:
        border_center = [0.5 * cfg.size[0], 0.5 * cfg.size[1], -0.5 * step_height]
        border_inner_size = terrain_size
        make_borders = make_border(cfg.size, border_inner_size, step_height, border_center)
        meshes_list += make_borders

    # generate the terrain
    terrain_center = [0.5 * cfg.size[0], 0.5 * cfg.size[1], 0.0]

    # Track accumulated distance from edge toward the center.
    accumulated_width_from_edge = 0.0

    # -- generate the stair pattern
    for k in range(num_steps):
        # Get the width of the current step.
        current_step_width = step_widths[k]

        # Compute the inner size enclosed by this step ring (box size).
        # box_size refers to the rectangle bounded by the outer edge of this step.
        # Original: terrain_size - 2 * k * width
        # New: terrain_size - 2 * accumulated_width_from_edge

        if cfg.holes:
            box_size = (cfg.platform_width, cfg.platform_width)  # Holes mode differs; keep original behavior.
            # Note: in Holes mode the original logic places pillars at fixed spots; width also changes thickness.
        else:
            box_size = (
                terrain_size[0] - 2 * accumulated_width_from_edge,
                terrain_size[1] - 2 * accumulated_width_from_edge,
            )

        # Compute geometric parameters.
        # -- Z height
        box_z = terrain_center[2] - total_height / 2 - (k + 1) * step_height / 2.0

        # -- Offset: distance from terrain center to the current wall center.
        # Original: (k + 0.5) * fixed_width
        # New: accumulated_width_from_edge + 0.5 * current_step_width
        # We already advanced "accumulated"; add half wall thickness to get the wall center.
        dist_to_wall_center = accumulated_width_from_edge + 0.5 * current_step_width
        box_offset = dist_to_wall_center

        # -- dimensions
        box_height = total_height - (k + 1) * step_height

        # generate the boxes
        # top/bottom (horizontal edges; usually span full width)
        # Dimensions: (outer width, step thickness, height)
        box_dims_tb = (box_size[0], current_step_width, box_height)

        # -- top
        box_pos = (terrain_center[0], terrain_center[1] + terrain_size[1] / 2.0 - box_offset, box_z)
        box_top = trimesh.creation.box(box_dims_tb, trimesh.transformations.translation_matrix(box_pos))
        # -- bottom
        box_pos = (terrain_center[0], terrain_center[1] - terrain_size[1] / 2.0 + box_offset, box_z)
        box_bottom = trimesh.creation.box(box_dims_tb, trimesh.transformations.translation_matrix(box_pos))

        # right/left (vertical edges; length minus two thicknesses to avoid overlap)
        if cfg.holes:
            box_dims_lr = (current_step_width, box_size[1], box_height)
        else:
            # Key: subtract 2 * current_step_width.
            box_dims_lr = (current_step_width, box_size[1] - 2 * current_step_width, box_height)

        # -- right
        box_pos = (terrain_center[0] + terrain_size[0] / 2.0 - box_offset, terrain_center[1], box_z)
        box_right = trimesh.creation.box(box_dims_lr, trimesh.transformations.translation_matrix(box_pos))
        # -- left
        box_pos = (terrain_center[0] - terrain_size[0] / 2.0 + box_offset, terrain_center[1], box_z)
        box_left = trimesh.creation.box(box_dims_lr, trimesh.transformations.translation_matrix(box_pos))

        meshes_list += [box_top, box_bottom, box_right, box_left]

        # Update accumulated distance for the next step.
        accumulated_width_from_edge += current_step_width

    # generate final box for the middle of the terrain (Center Platform)
    # Center platform size = total size - 2 * (sum of step widths).
    final_hole_size_x = terrain_size[0] - 2 * accumulated_width_from_edge
    final_hole_size_y = terrain_size[1] - 2 * accumulated_width_from_edge

    box_dims = (
        final_hole_size_x,
        final_hole_size_y,
        step_height,
    )
    box_pos = (terrain_center[0], terrain_center[1], terrain_center[2] - total_height - step_height / 2)
    box_middle = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
    meshes_list.append(box_middle)

    # origin of the terrain
    origin = np.array([terrain_center[0], terrain_center[1], -(num_steps + 1) * step_height])

    return meshes_list, origin


from isaaclab.terrains import MeshPyramidStairsTerrainCfg


@configclass
class RandomWidthInvertMeshPyramidStairsTerrainCfg(MeshPyramidStairsTerrainCfg):
    """Configuration for a pyramid stair mesh terrain."""

    function = random_width_inverted_pyramid_stairs_terrain

    step_width: float = MISSING
    """The width of the steps (in m)."""
