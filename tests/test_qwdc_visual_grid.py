import torch

from recap.qwdc_visual_grid import internvl_tile_grid, project_internvl_token_maps, square_grid_side


def test_square_grid_side():
    assert square_grid_side(576) == 24
    assert square_grid_side(575) is None


def test_internvl_tile_grid_matches_landscape_layout():
    assert internvl_tile_grid((448, 896), min_patches=1, max_patches=12) == (2, 1)


def test_internvl_projection_preserves_signed_sum():
    # Two 2x2 high-resolution views followed by one 2x2 thumbnail.
    values = torch.arange(1, 13, dtype=torch.float32)
    projected = project_internvl_token_maps(
        values,
        image_size=(448, 896),
        min_patches=1,
        max_patches=12,
        output_bins=4,
    )
    assert projected.shape == (16,)
    assert torch.isclose(projected.sum(), values.sum(), atol=1e-4)


def test_internvl_projection_handles_multiple_maps():
    values = torch.stack([torch.ones(12), -torch.ones(12)])
    projected = project_internvl_token_maps(
        values,
        image_size=(448, 896),
        min_patches=1,
        max_patches=12,
        output_bins=4,
    )
    assert projected.shape == (2, 16)
    assert torch.allclose(projected.sum(dim=-1), torch.tensor([12.0, -12.0]), atol=1e-4)
