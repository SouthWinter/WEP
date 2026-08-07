import numpy as np
import pytest

from recap.metrics import average_precision
from scripts.build_wep_full_state_probe import _refresh_reused_rows


def _cell():
    return {
        "name": "model-dataset",
        "labels": np.asarray([0, 1, 0, 1], dtype=np.int64),
        "confidence": np.asarray([0.1, 0.8, 0.2, 0.7], dtype=np.float64),
        "wep": np.asarray([0.2, 0.9, 0.1, 0.6], dtype=np.float64),
    }


def test_refresh_reused_rows_updates_only_current_risk_metrics():
    cell = _cell()
    previous = {
        "name": cell["name"],
        "num_samples": 4,
        "confidence_ap": average_precision(
            cell["labels"].tolist(), cell["confidence"].tolist()
        ),
        "probe_ap": 0.625,
        "probe_auroc": 0.75,
        "probe_aurc": 0.2,
        "selections": [{"fold": 0, "layer": 8, "alpha": 1e-4}],
    }

    refreshed = _refresh_reused_rows([previous], [cell])[0]

    assert refreshed["probe_ap"] == previous["probe_ap"]
    assert refreshed["selections"] == previous["selections"]
    assert refreshed["wep_ap"] == average_precision(
        cell["labels"].tolist(), cell["wep"].tolist()
    )


def test_refresh_reused_rows_rejects_alignment_changes():
    cell = _cell()
    previous = {
        "name": cell["name"],
        "num_samples": 4,
        "confidence_ap": 0.0,
    }

    with pytest.raises(ValueError, match="confidence alignment changed"):
        _refresh_reused_rows([previous], [cell])
