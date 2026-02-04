# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import trimesh
from isaaclab.terrains import TerrainImporter
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh


class TerrainHeightMap:
    """Global terrain height map built via ray casting, providing efficient queries and sampling.

    This class builds a global height map from the terrain mesh and provides multiple sampling/query methods.
    All tensors are kept on the specified device to avoid extra host-device transfers downstream.
    """

    def __init__(
        self,
        terrain: HeightMapTerrainImporter,
        resolution: float,
        z_margin: float = 1.0,
        device: Optional[str] = None,
    ):
        """Build a global height map from the terrain mesh via ray casting.

        Args:
            terrain: HeightMapTerrainImporter instance with a terrain_mesh attribute.
            resolution: Sampling resolution of the height map (meters).
            z_margin: Extra height above the terrain for ray starts (meters).
            device: Tensor device; defaults to terrain.device.

        Raises:
            RuntimeError: If the terrain mesh is unavailable.
        """
        mesh = getattr(terrain, "terrain_mesh", None)
        if mesh is None:
            raise RuntimeError("Terrain mesh is not available; ensure HeightMapTerrainImporter is in use.")

        bounds = mesh.bounds
        min_x, min_y, _ = bounds[0]
        max_x, max_y, max_z = bounds[1]

        device_obj = torch.device(device or terrain.device)
        x_coords = torch.arange(min_x, max_x + resolution, resolution, device=device_obj)
        y_coords = torch.arange(min_y, max_y + resolution, resolution, device=device_obj)
        grid_x, grid_y = torch.meshgrid(x_coords, y_coords, indexing="xy")

        ray_starts = torch.stack(
            (
                grid_x.reshape(-1),
                grid_y.reshape(-1),
                torch.full((grid_x.numel(),), max_z + z_margin, device=device_obj),
            ),
            dim=-1,
        )
        ray_dirs = torch.zeros_like(ray_starts)
        ray_dirs[:, 2] = -1.0

        wp_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device or terrain.device)
        ray_hits, _, _, _ = raycast_mesh(ray_starts, ray_dirs, wp_mesh)

        heights = ray_hits[:, 2].view(grid_x.shape)
        heights = torch.where(torch.isinf(heights), torch.full_like(heights, float("nan")), heights)

        # Store attributes.
        self.x_coords = x_coords
        self.y_coords = y_coords
        self.heights = heights
        self.resolution = resolution
        self.bounds_xy = (float(min_x), float(max_x), float(min_y), float(max_y))
        self.device = device_obj
        self.heights_blurred: Optional[torch.Tensor] = None

        # Precompute bounds tensor to avoid re-creating it.
        self._bounds_tensor = torch.tensor([min_x, max_x, min_y, max_y], device=device_obj, dtype=heights.dtype)

    def compute_blurred(
        self, kernel_size: int = 5, sigma: float = 1.0, use_uniform_kernel: bool = False
    ) -> torch.Tensor:
        """Compute a blurred height map to smooth height variations.

        Args:
            kernel_size: Blur kernel size (must be odd). Defaults to 5.
            sigma: Standard deviation for Gaussian kernel (only when use_uniform_kernel=False).
            use_uniform_kernel: Whether to use an all-ones mean kernel (uniform blur).

        Returns:
            Blurred height map tensor with the same shape as self.heights.
        """
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size 必须为奇数，当前值为 {kernel_size}")

        # Handle NaNs: fill with the mean of valid heights.
        heights_filled = self.heights.clone()
        nan_mask = torch.isnan(heights_filled)
        if nan_mask.any():
            # Fill NaNs with the mean of valid heights.
            valid_mean = heights_filled[~nan_mask].mean()
            heights_filled[nan_mask] = valid_mean

        # Prepare input: add batch and channel dims (1, 1, H, W).
        heights_input = heights_filled.unsqueeze(0).unsqueeze(0)

        if use_uniform_kernel:
            # Create an all-ones mean kernel (normalized).
            kernel_2d = torch.ones(kernel_size, kernel_size, dtype=torch.float32, device=self.device)
            kernel_2d = kernel_2d / (kernel_size * kernel_size)  # Normalize.
            kernel_2d = kernel_2d.view(1, 1, kernel_size, kernel_size)
        else:
            # Create a Gaussian kernel.
            kernel_range = torch.arange(kernel_size, dtype=torch.float32, device=self.device)
            kernel_range = kernel_range - kernel_size // 2
            gaussian_1d = torch.exp(-(kernel_range**2) / (2 * sigma**2))
            gaussian_1d = gaussian_1d / gaussian_1d.sum()

            # Build a 2D Gaussian kernel.
            kernel_2d = gaussian_1d.view(-1, 1) * gaussian_1d.view(1, -1)
            kernel_2d = kernel_2d.view(1, 1, kernel_size, kernel_size)

        # Apply blur.
        padding = kernel_size // 2
        heights_blurred = F.conv2d(heights_input, kernel_2d, padding=padding)

        # Remove extra dims and restore NaN positions.
        heights_blurred = heights_blurred.squeeze(0).squeeze(0)
        heights_blurred[nan_mask] = float("nan")

        self.heights_blurred = heights_blurred
        return heights_blurred

    def sample_local_heights(
        self,
        centers_xy: torch.Tensor,
        yaw: torch.Tensor,
        patch_size: Tuple[float, float] = (1.6, 1.2),
        patch_resolution: float = 0.1,
        *,
        use_blurred: bool = False,
        fill_value: float = 10.0,
        return_mask: bool = False,
        return_positions: bool = False,
        return_statistics: bool = False,
        neighborhood_radius: float = 0.03,
        statistics_noise: bool = True,
        noise_magnitude: float | torch.Tensor = 0.01,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Crop a local height patch aligned with robot yaw, optionally returning statistics.

        Args:
            centers_xy: Sample centers in the height-map frame (usually world), shape (N, 2).
            yaw: Robot yaw angles (radians), shape (N,).
            patch_size: Local patch size (length, width) in meters.
            patch_resolution: Local sampling resolution in meters.
            use_blurred: Whether to sample from the blurred height map.
            fill_value: Fill value for out-of-bounds/invalid samples.
            return_mask: If True, return a validity mask; otherwise None.
            return_positions: If True, return world positions (x, y, z) for each sample; otherwise None.
                Note: return_positions and return_statistics are mutually exclusive.
            return_statistics: If True, return statistics (mean/std) instead of raw heights.
            neighborhood_radius: Radius for neighborhood sampling when return_statistics=True (meters).
            statistics_noise: If True, add zero-mean noise to neighborhood heights to improve robustness.
            noise_magnitude: Upper bound of noise std when statistics_noise=True; scalar or shape
                (N,) / (N, 1, ...) tensor, N is batch size.

        Returns:
            Unified return (heights_or_mean, std_or_none, mask_or_none, positions_or_none):

            - heights_or_mean: shape (N, W, L)
                * return_statistics=False: raw heights
                * return_statistics=True: neighborhood mean

            - std_or_none: shape (N, W, L) or None
                * return_statistics=False: None
                * return_statistics=True: neighborhood std

            - mask_or_none: shape (N, W, L) or None
                * return_mask=False: None
                * return_mask=True: bool mask, True means within map bounds

            - positions_or_none: shape (N, W, L, 3) or None
                * return_positions=False: None
                * return_positions=True: world positions (x, y, z)
                * return_statistics=True: must be None (mutually exclusive)
        """
        # === Argument validation ===
        if centers_xy.ndim != 2 or centers_xy.shape[1] != 2:
            raise ValueError(f"centers_xy must have shape (N, 2), got {centers_xy.shape}")
        if centers_xy.shape[0] == 0:
            raise ValueError("centers_xy must contain at least one sample")
        if yaw.ndim != 1 or yaw.shape[0] != centers_xy.shape[0]:
            raise ValueError("yaw must be a 1D tensor with the same batch size as centers_xy.")
        if patch_resolution <= 0.0:
            raise ValueError("patch_resolution must be positive.")

        length, width = patch_size
        if length <= 0.0 or width <= 0.0:
            raise ValueError("patch_size dimensions must be positive.")

        length_steps = length / patch_resolution
        width_steps = width / patch_resolution
        if not math.isclose(length_steps, round(length_steps), rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("length / patch_resolution 必须为整数。")
        if not math.isclose(width_steps, round(width_steps), rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("width / patch_resolution 必须为整数。")

        if return_statistics and return_positions:
            raise ValueError("return_statistics 与 return_positions 不能同时为 True。")

        # === Prepare base data ===
        batch_size = centers_xy.shape[0]
        dtype = self.heights.dtype
        device = self.heights.device

        centers_xy = centers_xy.to(device=device, dtype=dtype)
        yaw = yaw.to(device=device, dtype=dtype)

        samples_length = int(round(length_steps)) + 1
        samples_width = int(round(width_steps)) + 1

        # === Compute grid offsets (robot frame) ===
        offsets_length = (
            torch.arange(samples_length, device=device, dtype=dtype) - (samples_length - 1) / 2
        ) * patch_resolution
        offsets_width = (
            torch.arange(samples_width, device=device, dtype=dtype) - (samples_width - 1) / 2
        ) * patch_resolution

        # Adjust meshgrid order to match view(batch_size, samples_width, samples_length).
        # Iterate width (y) first, then length (x).
        grid_y, grid_x = torch.meshgrid(offsets_width, offsets_length, indexing="ij")
        offsets_local = torch.stack((grid_x.reshape(-1), grid_y.reshape(-1)), dim=-1)  # (W*L, 2)

        # === Rotate into world frame ===
        cos_yaw = torch.cos(yaw)  # (N,)
        sin_yaw = torch.sin(yaw)
        rotation = torch.stack(
            [torch.stack([cos_yaw, -sin_yaw], dim=-1), torch.stack([sin_yaw, cos_yaw], dim=-1)], dim=-2
        )  # (N, 2, 2)

        # Broadcasted compute: (N, 2, 2) @ (1, L*W, 2).T -> (N, 2, L*W) -> (N, L*W, 2)
        offsets_world = (rotation @ offsets_local.T.unsqueeze(0)).transpose(1, 2)  # (N, L*W, 2)

        # Add center positions.
        sample_positions = centers_xy.unsqueeze(1) + offsets_world  # (N, L*W, 2)

        # === Sample heights ===
        if return_statistics:
            # Statistics mode: sample a neighborhood around each grid point.
            heights_out, std_out, mask_out = self._compute_statistics(
                sample_positions.reshape(batch_size, samples_width, samples_length, 2),
                rotation,
                neighborhood_radius,
                use_blurred,
                fill_value,
                return_mask,
                statistics_noise,
                noise_magnitude,
            )
            sample_positions_3d = torch.cat(
                [sample_positions.view(batch_size, samples_width, samples_length, 2), heights_out.unsqueeze(-1)],
                dim=-1,
            )
            return heights_out, std_out, mask_out, sample_positions_3d
        else:
            # Raw height mode: sample directly.
            heights_flat, mask_flat = self.sample_heights(
                sample_positions.reshape(-1, 2),
                use_blurred=use_blurred,
                fill_value=None if return_positions else fill_value,
                return_mask=True,
            )

            heights = heights_flat.view(batch_size, samples_width, samples_length)
            valid = mask_flat.view(batch_size, samples_width, samples_length)

            # Apply fill value.
            if fill_value is not None and not return_positions:
                fill = torch.tensor(fill_value, device=device, dtype=dtype)
                heights = torch.where(valid, heights, fill)

            # Prepare return values.
            mask_out = valid if return_mask else None
            positions_out = None

            if return_positions:
                sample_positions_3d = torch.cat(
                    # [sample_positions.view(batch_size, samples_length, samples_width, 2), heights.unsqueeze(-1)], dim=-1
                    [sample_positions.view(batch_size, samples_width, samples_length, 2), heights.unsqueeze(-1)],
                    dim=-1,
                )
                if fill_value is not None:
                    fill = torch.tensor(fill_value, device=device, dtype=dtype)
                    sample_positions_3d[..., 2] = torch.where(valid, sample_positions_3d[..., 2], fill)
                positions_out = sample_positions_3d

            return heights, None, mask_out, positions_out

    def _compute_statistics(
        self,
        grid_positions: torch.Tensor,  # (N, W, L, 2)
        rotation: torch.Tensor,  # (N, 2, 2)
        neighborhood_radius: float,
        use_blurred: bool,
        fill_value: float,
        return_mask: bool,
        statistics_noise: bool,
        noise_magnitude: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Compute neighborhood statistics (mean/std) for each grid point.

        Args:
            grid_positions: Grid center positions (N, W, L, 2).
            rotation: Rotation matrices (N, 2, 2).
            neighborhood_radius: Neighborhood radius.
            statistics_noise: Whether to add noise to neighborhood samples.
            noise_magnitude: Upper bound for noise std; scalar or batch-aligned tensor.
            Other parameters are the same as sample_local_heights.

        Returns:
            (mean, std, mask_or_none) with dimensions (N, W, L)
        """
        N, W, L, _ = grid_positions.shape
        dtype = self.heights.dtype
        device = self.heights.device

        # Build neighborhood offset pattern (robot frame).
        offsets_pattern = [
            [0.0, 0.0],
            [neighborhood_radius, 0.0],
            [-neighborhood_radius, 0.0],
            [0.0, neighborhood_radius],
            [0.0, -neighborhood_radius],
        ]

        offsets_local = torch.tensor(offsets_pattern, device=device, dtype=dtype)  # (K, 2)
        K = len(offsets_pattern)

        # Rotate neighborhood offsets into world frame.
        offsets_world = (rotation @ offsets_local.T).transpose(1, 2)  # (N, K, 2)

        # Add neighborhood offsets for each grid point.
        # grid_positions: (N, W, L, 2) -> (N, W, L, 1, 2)
        # offsets_world: (N, K, 2) -> (N, 1, 1, K, 2)
        neighbor_positions = grid_positions.unsqueeze(-2) + offsets_world.view(N, 1, 1, K, 2)  # (N, W, L, K, 2)

        # Sample heights for all neighborhood points.
        heights, mask = self.sample_heights(
            neighbor_positions.reshape(-1, 2),
            use_blurred=use_blurred,
            fill_value=None,
            return_mask=True,
        )

        # Reshape to (N, W, L, K).
        heights = heights.view(N, W, L, K)
        mask = mask.view(N, W, L, K)

        if statistics_noise:
            max_noise_std = torch.as_tensor(noise_magnitude, device=device, dtype=dtype)
            if max_noise_std.ndim == 0:
                max_noise_std = max_noise_std.view(1)

            leading_dim = max_noise_std.shape[0]
            if leading_dim not in (1, N):
                raise ValueError(f"noise_magnitude leading dimension must be 1 or {N}, got {leading_dim}.")

            # Broadcast to match (N, W, L, K) by appending singleton dims as needed.
            while max_noise_std.ndim < heights.ndim:
                max_noise_std = max_noise_std.unsqueeze(-1)

            heights += torch.randn_like(heights) * max_noise_std

        # Compute statistics.
        mask_f = mask.to(dtype=dtype)
        counts = mask_f.sum(dim=-1)
        counts_clamped = torch.clip(counts, min=1.0)

        sum_heights = (heights * mask_f).sum(dim=-1)
        mean = sum_heights / counts_clamped

        diff = heights - mean.unsqueeze(-1)
        var = (mask_f * diff * diff).sum(dim=-1) / counts_clamped
        std = torch.sqrt(torch.clip(var, min=0.0))

        valid = counts > 0

        # Apply fill value.
        if fill_value is not None:
            fill = torch.tensor(fill_value, device=device, dtype=dtype)
            mean = torch.where(valid, mean, fill)
            std = torch.where(valid, std, fill)

        mask_out = valid if return_mask else None
        return mean, std, mask_out

    def sample_heights(
        self,
        positions_xy: torch.Tensor,
        *,
        use_blurred: bool = False,
        fill_value: float | None = 10.0,
        return_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Sample heights at arbitrary (x, y) positions.

        Args:
            positions_xy: Positions in world or height-map frame, shape (N, 2).
            use_blurred: Whether to sample from the blurred height map.
            fill_value: Fill value for out-of-bounds positions (None keeps raw values).
            return_mask: If True, also return a bool mask (True within map bounds).

        Returns:
            heights: Height values of shape (N,); if return_mask=True, also returns mask.
        """
        # Argument validation.
        if positions_xy.ndim != 2 or positions_xy.shape[1] != 2:
            raise ValueError(f"positions_xy must have shape (N, 2), got {positions_xy.shape}")
        if positions_xy.shape[0] == 0:
            raise ValueError("positions_xy must contain at least one sample")

        dtype = self.heights.dtype
        device = self.heights.device

        positions = positions_xy.to(device=device, dtype=dtype)

        min_x_t, max_x_t, min_y_t, max_y_t = self._bounds_tensor.unbind()

        valid_mask = (
            (positions[:, 0] >= min_x_t)
            & (positions[:, 0] <= max_x_t)
            & (positions[:, 1] >= min_y_t)
            & (positions[:, 1] <= max_y_t)
        )

        resolution_t = torch.tensor(self.resolution, device=device, dtype=dtype)
        x_idx = torch.round((positions[:, 0] - min_x_t) / resolution_t).to(dtype=torch.long)
        y_idx = torch.round((positions[:, 1] - min_y_t) / resolution_t).to(dtype=torch.long)

        height_h, height_w = self.heights.shape
        x_idx_clamped = x_idx.clamp_(0, height_w - 1)
        y_idx_clamped = y_idx.clamp_(0, height_h - 1)

        source_heights = self.heights_blurred if use_blurred and self.heights_blurred is not None else self.heights

        linear_idx = y_idx_clamped * height_w + x_idx_clamped
        samples = torch.take(source_heights.reshape(-1), linear_idx)

        if fill_value is not None:
            fill = torch.tensor(fill_value, device=device, dtype=dtype)
            samples = torch.where(valid_mask, samples, fill)

        if return_mask:
            return samples, valid_mask
        return samples


class HeightMapTerrainImporter(TerrainImporter):
    """Terrain importer that retains a copy of the generated mesh for height-map extraction."""

    def __init__(self, cfg):
        self._terrain_mesh: Optional[trimesh.Trimesh] = None
        super().__init__(cfg)

    def import_mesh(self, name: str, mesh: trimesh.Trimesh):
        if name == "terrain":
            # store a copy so downstream code can access the exact mesh that was added to the stage
            self._terrain_mesh = mesh.copy()
        super().import_mesh(name, mesh)

    @property
    def terrain_mesh(self) -> Optional[trimesh.Trimesh]:
        return self._terrain_mesh
