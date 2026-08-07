"""Local fidelity diagnostics for WEP's source-token readout.

The diagnostics stay inside the attention sublayer. They test whether the
stored token contributions close to the projected attention update and how
well that first-order projection tracks the exact local candidate-margin
change. No backward pass or additional model forward is required.
"""

from __future__ import annotations

from typing import Any


def local_readout_fidelity(
    *,
    pre_hidden,
    attention_output,
    source_contributions,
    readout,
    candidate_logits_before,
    candidate_logits_after,
):
    """Return compact candidate-wise local readout diagnostics."""

    import torch

    source_sum = source_contributions.float().sum(dim=-1)
    linear_delta = torch.einsum("cd,d->c", readout.float(), attention_output.float())

    from recap.qwdc import candidate_margins

    exact_delta = (
        candidate_margins(candidate_logits_after.float())
        - candidate_margins(candidate_logits_before.float())
    )
    closure_scale = source_sum.abs() + linear_delta.abs()
    linear_scale = linear_delta.abs() + exact_delta.abs()
    closure_error = (source_sum - linear_delta).abs()
    linearization_error = (linear_delta - exact_delta).abs()
    sign_product = linear_delta * exact_delta
    sign_agreement = torch.where(
        (linear_delta.abs() <= 1e-8) | (exact_delta.abs() <= 1e-8),
        torch.full_like(linear_delta, float("nan")),
        (sign_product > 0).float(),
    )
    return {
        "source_sum": source_sum.detach().cpu(),
        "linear_delta": linear_delta.detach().cpu(),
        "exact_margin_delta": exact_delta.detach().cpu(),
        "closure_abs_error": closure_error.detach().cpu(),
        "closure_symmetric_error": (
            closure_error / closure_scale.clamp_min(1e-8)
        ).detach().cpu(),
        "linearization_abs_error": linearization_error.detach().cpu(),
        "linearization_symmetric_error": (
            linearization_error / linear_scale.clamp_min(1e-8)
        ).detach().cpu(),
        "sign_agreement": sign_agreement.detach().cpu(),
    }


def pack_readout_fidelity(layer_indices: list[int], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pack per-layer tensors into a compact JSON-serializable record."""

    if len(layer_indices) != len(rows):
        raise ValueError(
            f"Expected one fidelity row per layer, got {len(rows)} rows for "
            f"{len(layer_indices)} layers"
        )
    # Derived errors and sign agreement are recomputed by the report script.
    # Storing only the three primitive deltas keeps audit JSONL compact.
    fields = ("source_sum", "linear_delta", "exact_margin_delta")
    return {
        "layer_indices": [int(value) for value in layer_indices],
        **{
            field: [
                [float(value) for value in row[field].tolist()]
                for row in rows
            ]
            for field in fields
        },
    }


def compact_readout_fidelity_record(record: dict[str, Any]) -> dict[str, Any]:
    """Keep only identifiers, candidate logits, and primitive audit tensors."""

    fidelity = record.get("qwdc_readout_fidelity")
    if not fidelity:
        raise ValueError("Record does not contain qwdc_readout_fidelity")
    fields = ("layer_indices", "source_sum", "linear_delta", "exact_margin_delta")
    return {
        key: record.get(key)
        for key in (
            "sample_id",
            "dataset",
            "model",
            "candidate_labels",
            "candidate_logits",
        )
    } | {
        "qwdc_readout_fidelity": {
            field: fidelity[field]
            for field in fields
        }
    }
