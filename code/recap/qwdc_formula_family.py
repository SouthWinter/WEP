"""Compact formula-family route risks for WEP variants."""

from __future__ import annotations

from typing import Sequence


def formula_family_layer_risks(
    per_layer_evidence,
    layer_gates,
    subject_witness,
    object_witness,
    *,
    coverage: float,
    prediction_index: int,
    layer_indices: Sequence[int],
    per_layer_direct_visual_evidence=None,
) -> dict[str, float]:
    """Compute compact route risks for several WEP formula families.

    Inputs are tensors already available during scoring:
    ``per_layer_evidence`` has shape ``[layers, candidates, visual_tokens]`` and
    ``layer_gates`` has shape ``[candidates, layers]``. Returned keys are
    prefixed by the formula family, e.g. ``full_wep:layer24_positive``.
    """

    import torch

    visual = per_layer_evidence[:, int(prediction_index), :].float()
    direct_visual = None
    if per_layer_direct_visual_evidence is not None:
        direct_visual = per_layer_direct_visual_evidence[:, int(prediction_index), :].float()
    gates = layer_gates[int(prediction_index)].float()
    subject = _norm_pos(subject_witness.float())
    obj = _norm_pos(object_witness.float())
    union = _norm_pos(torch.maximum(subject, obj))
    uniform = torch.full_like(subject, 1.0 / max(1, subject.numel()))

    out: dict[str, float] = {}
    for pos, layer in enumerate(layer_indices):
        evidence = visual[pos]
        gate = float(gates[pos].item()) if pos < gates.numel() else 1.0
        # Final WEP shares candidate-level visual coverage across routes; the
        # validation portfolio, rather than a hand-designed margin gate, selects layers.
        _add_signed(out, "full_wep", int(layer), evidence, subject, obj, scale=float(coverage))
        _add_signed(out, "no_gate", int(layer), evidence, subject, obj, scale=float(coverage))
        _add_signed(out, "with_layer_gate", int(layer), evidence, subject, obj, scale=float(coverage) * gate)
        # Formula ablations change one component at a time. They therefore use
        # the same candidate-level scale as final WEP; only the explicit
        # ``with_layer_gate`` variant retains the per-layer margin gate.
        _add_signed(out, "all_visual", int(layer), evidence, uniform, uniform, scale=float(coverage))
        _add_union(out, "no_subject_object", int(layer), evidence, union, scale=float(coverage))
        _add_unsigned(out, int(layer), evidence, subject, obj, scale=float(coverage))
        if direct_visual is not None:
            _add_signed(
                out,
                "no_transport",
                int(layer),
                direct_visual[pos],
                subject,
                obj,
                scale=float(coverage),
            )
    return out


def full_wep_layer_risks(formula_risks: dict[str, float], *, original: float | None = None) -> dict[str, float]:
    """Extract the canonical WEP route names from compact formula-family risks."""

    out = {}
    if original is not None:
        out["original"] = float(original)
    prefix = "full_wep:"
    out.update(
        {
            str(name)[len(prefix) :]: float(value)
            for name, value in formula_risks.items()
            if str(name).startswith(prefix)
        }
    )
    return out


def _norm_pos(tensor):
    import torch

    tensor = tensor.float().clamp_min(0.0)
    total = tensor.sum().clamp_min(1e-8)
    return tensor / total


def _pos_neg(evidence):
    positive = _norm_pos(evidence.clamp_min(0.0))
    negative = _norm_pos((-evidence).clamp_min(0.0))
    return positive, negative


def _add_signed(out: dict[str, float], family: str, layer: int, evidence, subject, obj, *, scale: float) -> None:
    import torch

    positive, negative = _pos_neg(evidence)
    support = torch.minimum(positive, subject).sum().minimum(torch.minimum(positive, obj).sum())
    contradiction = torch.maximum(torch.minimum(negative, subject).sum(), torch.minimum(negative, obj).sum())
    out[f"{family}:layer{layer}_positive"] = -float(scale) * float(support.item())
    out[f"{family}:layer{layer}_negative"] = float(scale) * float(contradiction.item())


def _add_union(out: dict[str, float], family: str, layer: int, evidence, union, *, scale: float) -> None:
    import torch

    positive, negative = _pos_neg(evidence)
    support = torch.minimum(positive, union).sum()
    contradiction = torch.minimum(negative, union).sum()
    out[f"{family}:layer{layer}_positive"] = -float(scale) * float(support.item())
    out[f"{family}:layer{layer}_negative"] = float(scale) * float(contradiction.item())


def _add_unsigned(out: dict[str, float], layer: int, evidence, subject, obj, *, scale: float) -> None:
    import torch

    magnitude = _norm_pos(evidence.abs())
    support = torch.minimum(magnitude, subject).sum().minimum(torch.minimum(magnitude, obj).sum())
    out[f"unsigned:layer{layer}_unsigned"] = -float(scale) * float(support.item())


__all__ = ["formula_family_layer_risks", "full_wep_layer_risks"]
