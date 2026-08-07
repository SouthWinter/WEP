import numpy as np

from scripts.build_wep_hidden_mlp_robustness import _features, _hidden_tensor, _mlp_parameter_count


def test_projection_width_keeps_requested_coordinates_from_every_layer():
    rows = [
        {
            "hidden_probe_layers": [0, 1],
            "hidden_probe_dim_per_layer": 3,
            "hidden_probe_features": [1, 2, 3, 4, 5, 6],
        },
        {
            "hidden_probe_layers": [0, 1],
            "hidden_probe_dim_per_layer": 3,
            "hidden_probe_features": [7, 8, 9, 10, 11, 12],
        },
    ]
    hidden, layers, stored = _hidden_tensor(rows)
    cell = {"hidden": hidden, "labels": np.asarray([0, 1]), "confidence": np.asarray([0.1, 0.2])}
    features = _features(cell, 2)
    assert (layers, stored) == (2, 3)
    assert features.tolist() == [[0.1, 1.0, 4.0, 2.0, 5.0], [0.2, 7.0, 10.0, 8.0, 11.0]]


def test_parameter_count_matches_two_hidden_layer_mlp():
    assert _mlp_parameter_count(5) == (5 + 1) * 64 + (64 + 1) * 16 + 17
