import numpy as np

from scripts.build_wep_multimodal_selector import (
    _features,
    _mlp_parameter_count,
    _multimodal_tensors,
)


def test_multimodal_tensor_preserves_layer_and_stream_layout():
    rows = [
        {
            "hidden_probe_layers": [0, 1],
            "hidden_probe_dim_per_layer": 2,
            "hidden_probe_features": [1, 2, 3, 4],
            "hidden_probe_context_streams": ["image", "question"],
            "hidden_probe_context_features": [10, 11, 20, 21, 30, 31, 40, 41],
        },
        {
            "hidden_probe_layers": [0, 1],
            "hidden_probe_dim_per_layer": 2,
            "hidden_probe_features": [5, 6, 7, 8],
            "hidden_probe_context_streams": ["image", "question"],
            "hidden_probe_context_features": [50, 51, 60, 61, 70, 71, 80, 81],
        },
    ]
    decision, context, layers, dim = _multimodal_tensors(rows)
    assert (layers, dim) == (2, 2)
    assert decision.shape == (2, 2, 2)
    assert context.shape == (2, 2, 2, 2)
    assert context[0, 1, 0].tolist() == [30, 31]
    assert context[0, 1, 1].tolist() == [40, 41]


def test_multimodal_features_include_confidence_and_three_streams():
    cell = {
        "labels": np.asarray([0, 1]),
        "confidence": np.asarray([0.1, 0.2]),
        "decision": np.asarray([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]),
        "context": np.asarray(
            [
                [[[10, 11], [20, 21]], [[30, 31], [40, 41]]],
                [[[50, 51], [60, 61]], [[70, 71], [80, 81]]],
            ]
        ),
    }
    features = _features(cell, 1)
    assert features.shape == (2, 7)
    assert features[0].tolist() == [0.1, 10.0, 30.0, 20.0, 40.0, 1.0, 3.0]


def test_multimodal_primary_capacity_is_comparable_to_decision_probe():
    decision_params = _mlp_parameter_count(36 * 16 + 1)
    multimodal_params = _mlp_parameter_count(36 * 3 * 6 + 1)
    assert multimodal_params > decision_params
    assert multimodal_params / decision_params < 1.2
