import numpy as np

from scripts.build_wep_halp_baseline import (
    _fixed_layer_position,
    _indices_for_fold,
    _parameter_count,
    _prepare_features,
)


def test_fixed_layer_position_selects_cached_three_quarter_depth():
    assert _fixed_layer_position([9, 18, 26, 35], 0.75) == 2
    assert _fixed_layer_position([8, 16, 23, 31], 0.75) == 2


def test_confidence_feature_uses_training_statistics_only():
    train, test = _prepare_features(
        np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        np.asarray([[5.0, 6.0]], dtype=np.float32),
        variant="halp_qt_conf",
        train_confidence=np.asarray([1.0, 3.0]),
        test_confidence=np.asarray([5.0]),
    )
    assert train.tolist() == [[1.0, 2.0, -1.0], [3.0, 4.0, 1.0]]
    assert test.tolist() == [[5.0, 6.0, 3.0]]


def test_halp_parameter_count_includes_batchnorm_affine_parameters():
    expected = (
        (4096 + 1) * 512
        + (512 + 1) * 256
        + (256 + 1) * 128
        + (128 + 1)
        + 2 * (512 + 256 + 128)
    )
    assert _parameter_count(4096) == expected


def test_image_group_fold_keeps_repeated_images_together():
    cell = {
        "labels": np.asarray([0, 1, 0]),
        "groups": ["same-image", "same-image", "other-image"],
    }
    memberships = []
    for fold in range(5):
        _, test = _indices_for_fold(cell, fold, fold_seed=0)
        memberships.append(set(test.tolist()))
    assert any({0, 1}.issubset(indices) for indices in memberships)
    assert not any((0 in indices) != (1 in indices) for indices in memberships)
