import json

import torch

from recap.qwdc import candidate_margins
from recap.qwdc_readout_fidelity import (
    compact_readout_fidelity_record,
    local_readout_fidelity,
    pack_readout_fidelity,
)
from scripts.audit_wep_readout_fidelity import summarize


def test_local_readout_fidelity_closes_source_decomposition():
    pre = torch.tensor([0.4, -0.2, 0.8])
    update = torch.tensor([0.1, 0.2, -0.1])
    readout = torch.tensor([[0.3, -0.4, 0.2], [-0.3, 0.4, -0.2]])
    source = torch.tensor(
        [
            [0.01, -0.03, 0.01],
            [-0.01, 0.03, -0.01],
        ]
    )
    logits_before = torch.tensor([0.6, -0.2])
    exact_linear = torch.einsum("cd,d->c", readout, update)
    source[:, -1] += exact_linear - source.sum(dim=-1)
    logits_after = logits_before + torch.tensor([0.03, -0.01])
    result = local_readout_fidelity(
        pre_hidden=pre,
        attention_output=update,
        source_contributions=source,
        readout=readout,
        candidate_logits_before=logits_before,
        candidate_logits_after=logits_after,
    )
    assert torch.allclose(result["source_sum"], result["linear_delta"], atol=1e-7)
    assert torch.all(result["closure_symmetric_error"] < 1e-6)
    assert torch.allclose(
        result["exact_margin_delta"],
        candidate_margins(logits_after) - candidate_margins(logits_before),
    )


def test_pack_and_summarize_predicted_candidate(tmp_path):
    rows = []
    for scale in (1.0, 2.0, 3.0):
        tensor = torch.tensor([scale, -scale])
        rows.append(
            {
                "source_sum": tensor,
                "linear_delta": tensor,
                "exact_margin_delta": 0.9 * tensor,
                "closure_abs_error": torch.zeros(2),
                "closure_symmetric_error": torch.zeros(2),
                "linearization_abs_error": 0.1 * tensor.abs(),
                "linearization_symmetric_error": torch.full((2,), 0.05263158),
                "sign_agreement": torch.ones(2),
            }
        )
    record = {
        "candidate_logits": [2.0, 1.0],
        "qwdc_readout_fidelity": pack_readout_fidelity([1, 2, 3], rows),
    }
    path = tmp_path / "scores.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    report = summarize(path, model_name="toy")
    assert report["num_records"] == 1
    assert report["num_layers"] == 3
    assert report["overall"]["sign_agreement"] == 1.0
    assert report["overall"]["spearman_linear_vs_exact"] == 1.0


def test_compact_record_preserves_the_report_contract():
    fidelity = {
        "layer_indices": [3],
        "source_sum": [[0.1, -0.1]],
        "linear_delta": [[0.1, -0.1]],
        "exact_margin_delta": [[0.09, -0.09]],
    }
    record = {
        "sample_id": "sample-1",
        "dataset": "toy",
        "model": "toy-model",
        "candidate_labels": ["yes", "no"],
        "candidate_logits": [2.0, 1.0],
        "question": "This large field must be discarded.",
        "qwdc_token_maps": {"large": [1, 2, 3]},
        "qwdc_readout_fidelity": fidelity,
    }
    compact = compact_readout_fidelity_record(record)
    assert compact["qwdc_readout_fidelity"] == fidelity
    assert compact["candidate_logits"] == [2.0, 1.0]
    assert "question" not in compact
    assert "qwdc_token_maps" not in compact
