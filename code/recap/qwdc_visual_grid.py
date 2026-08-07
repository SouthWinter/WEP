"""Spatial projection helpers for visual-token witness maps."""

from __future__ import annotations

import math
from typing import Sequence


def square_grid_side(token_count: int) -> int | None:
    side = math.isqrt(max(0, int(token_count)))
    return side if side * side == int(token_count) else None


def internvl_tile_grid(
    image_size: Sequence[int],
    *,
    min_patches: int,
    max_patches: int,
    tile_size: Sequence[int] = (448, 448),
) -> tuple[int, int]:
    """Mirror the InternVL/GOT-OCR2 aspect-ratio tile selection."""

    image_height, image_width = (int(value) for value in image_size)
    tile_height, tile_width = (int(value) for value in tile_size)
    candidates = [
        (columns, rows)
        for columns in range(1, int(max_patches) + 1)
        for rows in range(1, int(max_patches) + 1)
        if int(min_patches) <= columns * rows <= int(max_patches)
    ]
    candidates.sort(key=lambda grid: grid[0] * grid[1])
    aspect_ratio = image_width / max(image_height, 1)
    area = image_width * image_height
    best_difference = float("inf")
    best_grid = (1, 1)
    for grid in candidates:
        difference = abs(aspect_ratio - grid[0] / grid[1])
        if difference < best_difference:
            best_difference = difference
            best_grid = grid
        elif difference == best_difference:
            tiled_area = tile_height * tile_width * grid[0] * grid[1]
            if area > 0.5 * tiled_area:
                best_grid = grid
    return best_grid


def project_internvl_token_maps(
    values,
    *,
    image_size: Sequence[int],
    min_patches: int,
    max_patches: int,
    output_bins: int,
):
    """Project InternVL's tiled views plus thumbnail back to one image grid.

    InternVL lays out high-resolution tiles in row-major order and appends a
    square thumbnail whenever more than one tile is used. This function
    preserves the signed sum of every map while returning a compact spatial
    grid suitable for bounding-box localization.
    """

    import torch
    import torch.nn.functional as functional

    tensor = torch.as_tensor(values).float()
    squeeze = tensor.ndim == 1
    if squeeze:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2:
        raise ValueError(f"Expected [tokens] or [maps,tokens], got {tuple(tensor.shape)}")

    columns, rows = internvl_tile_grid(
        image_size,
        min_patches=min_patches,
        max_patches=max_patches,
    )
    num_tiles = columns * rows
    num_views = num_tiles + (1 if num_tiles > 1 else 0)
    token_count = int(tensor.shape[-1])
    if token_count % num_views:
        raise ValueError(f"{token_count} visual tokens cannot be split across {num_views} InternVL views")
    tokens_per_view = token_count // num_views
    side = square_grid_side(tokens_per_view)
    if side is None:
        raise ValueError(f"InternVL view has non-square token count {tokens_per_view}")

    view_maps = tensor.reshape(tensor.shape[0], num_views, side, side)
    tiled_rows = []
    for row in range(rows):
        tiled_rows.append(torch.cat([view_maps[:, row * columns + col] for col in range(columns)], dim=-1))
    canvas = torch.cat(tiled_rows, dim=-2)

    if num_views > num_tiles:
        thumbnail = view_maps[:, -1:].contiguous()
        resized = functional.interpolate(
            thumbnail,
            size=canvas.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        resized = resized * (thumbnail.shape[-2] * thumbnail.shape[-1] / (canvas.shape[-2] * canvas.shape[-1]))
        canvas = canvas + resized

    bins = max(1, int(output_bins))
    if canvas.shape[-2:] != (bins, bins):
        source_area = canvas.shape[-2] * canvas.shape[-1]
        canvas = functional.interpolate(
            canvas.unsqueeze(1),
            size=(bins, bins),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        canvas = canvas * (source_area / (bins * bins))
    flattened = canvas.reshape(canvas.shape[0], bins * bins)
    return flattened[0] if squeeze else flattened
