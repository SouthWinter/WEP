import torch

from recap.qwdc_hidden_probe import project_hidden_state, select_hidden_probe_layers
from recap.qwdc_witness_route import extract_feature_row


def test_select_hidden_probe_layers_uses_normalized_depths():
    assert select_hidden_probe_layers(36, range(36)) == [9, 18, 26, 35]


def test_hidden_projection_is_deterministic_and_compact():
    hidden = torch.arange(32, dtype=torch.float32)
    first = project_hidden_state(hidden, output_dim=5, seed=7, layer_index=3)
    second = project_hidden_state(hidden, output_dim=5, seed=7, layer_index=3)
    other = project_hidden_state(hidden, output_dim=5, seed=8, layer_index=3)
    assert first.shape == (5,)
    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def test_hidden_projection_separates_modal_streams():
    hidden = torch.arange(32, dtype=torch.float32)
    image = project_hidden_state(
        hidden, output_dim=5, seed=7, layer_index=3, stream_index=1
    )
    question = project_hidden_state(
        hidden, output_dim=5, seed=7, layer_index=3, stream_index=2
    )
    assert not torch.equal(image, question)


def test_compact_feature_extraction_preserves_hidden_signature():
    record = {
        "sample_id": "x",
        "candidate_logits": [2.0, 0.0],
        "candidate_labels": ["yes", "no"],
        "target_answer": "yes",
        "qwdc_groundedness": [0.2, 0.1],
        "qwdc_layer_risks": {"original": -0.2},
        "qwdc_hidden_probe_layers": [1, 3],
        "qwdc_hidden_probe_dim_per_layer": 2,
        "qwdc_hidden_probe_seed": 9,
        "qwdc_hidden_probe_features": [1.0, 2.0, 3.0, 4.0],
        "qwdc_hidden_probe_context_streams": ["image", "question"],
        "qwdc_hidden_probe_context_features": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    }
    row = extract_feature_row(record)
    assert row["hidden_probe_layers"] == [1, 3]
    assert row["hidden_probe_dim_per_layer"] == 2
    assert row["hidden_probe_features"] == [1.0, 2.0, 3.0, 4.0]
    assert row["hidden_probe_context_streams"] == ["image", "question"]
    assert row["hidden_probe_context_features"] == [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
