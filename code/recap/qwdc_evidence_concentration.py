"""Compact concentration controls for per-layer signed visual evidence."""

from __future__ import annotations

import math
from typing import Any, Sequence


CONCENTRATION_FAMILIES = (
    "uniform_overlap",
    "tv",
    "entropy_concentration",
    "gini",
    "top10",
    "top20",
    "mass",
)


def evidence_concentration_features(
    per_layer_evidence,
    *,
    coverage: float,
    prediction_index: int,
    layer_indices: Sequence[int],
) -> dict[str, float]:
    """Summarize signed evidence maps without storing token-level tensors.

    Each sign is normalized independently, matching the global-reference
    branch of WEP. The returned values are compact per-layer scalars.
    """

    import torch

    visual = per_layer_evidence[:, int(prediction_index), :].float()
    output: dict[str, float] = {}
    for position, layer in enumerate(layer_indices):
        evidence = visual[position]
        positive_mass = float(evidence.clamp_min(0.0).sum().item())
        negative_mass = float((-evidence).clamp_min(0.0).sum().item())
        for sign, values, mass in (
            ("positive", evidence.clamp_min(0.0), positive_mass),
            ("negative", (-evidence).clamp_min(0.0), negative_mass),
        ):
            distribution = _normalize(values)
            stats = distribution_concentration(distribution)
            prefix = f"layer{int(layer)}_{sign}"
            for name, value in stats.items():
                output[f"{prefix}_{name}"] = float(value)
                output[f"{prefix}_{name}_coverage"] = float(coverage) * float(value)
            output[f"{prefix}_mass"] = float(mass)
            output[f"{prefix}_mass_coverage"] = float(coverage) * float(mass)
    return output


def distribution_concentration(distribution) -> dict[str, float]:
    """Return normalized concentration measures for a nonnegative vector."""

    import torch

    probabilities = _normalize(distribution.float()).flatten()
    count = int(probabilities.numel())
    if count <= 0 or float(probabilities.sum().item()) <= 1e-12:
        return {
            "tv": 0.0,
            "uniform_overlap": 0.0,
            "entropy_concentration": 0.0,
            "gini": 0.0,
            "top10": 0.0,
            "top20": 0.0,
        }

    uniform = torch.full_like(probabilities, 1.0 / count)
    tv = 0.5 * torch.abs(probabilities - uniform).sum()
    overlap = torch.minimum(probabilities, uniform).sum()
    if count <= 1:
        entropy_concentration = torch.zeros_like(tv)
        gini = torch.zeros_like(tv)
    else:
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
        entropy_concentration = 1.0 - entropy / math.log(count)
        sorted_probabilities = torch.sort(probabilities).values
        ranks = torch.arange(1, count + 1, dtype=probabilities.dtype, device=probabilities.device)
        raw_gini = torch.sum((2.0 * ranks - count - 1.0) * sorted_probabilities) / count
        gini = raw_gini * count / (count - 1.0)
    return {
        "tv": float(tv.item()),
        "uniform_overlap": float(overlap.item()),
        "entropy_concentration": float(entropy_concentration.item()),
        "gini": float(gini.item()),
        "top10": _top_fraction_mass(probabilities, 0.10),
        "top20": _top_fraction_mass(probabilities, 0.20),
    }


def concentration_record_from_score(record: dict[str, Any]) -> dict[str, float]:
    """Compute concentration features from a score row containing token maps."""

    import torch

    logits = [float(value) for value in record.get("candidate_logits", [])]
    if len(logits) < 2:
        raise ValueError("Concentration extraction requires at least two candidate logits")
    prediction_index = max(range(len(logits)), key=logits.__getitem__)
    per_layer = record.get("qwdc_per_layer_normalized_visual_evidence")
    if not isinstance(per_layer, list) or not per_layer:
        raise ValueError("Score row has no per-layer visual evidence maps")
    coverage_values = record.get("qwdc_coverage", [])
    coverage = float(coverage_values[prediction_index]) if prediction_index < len(coverage_values) else 1.0
    layers = [int(value) for value in record.get("qwdc_layer_indices", [])]
    if not layers:
        layers = list(range(len(per_layer)))
    return evidence_concentration_features(
        torch.tensor(per_layer, dtype=torch.float32),
        coverage=coverage,
        prediction_index=prediction_index,
        layer_indices=layers,
    )


def pack_concentration_features(
    features: dict[str, float],
    *,
    layer_indices: Sequence[int],
) -> dict[str, Any]:
    """Pack named concentration scalars into a compact JSON-friendly matrix."""

    layers = [int(layer) for layer in layer_indices]
    values = []
    for layer in layers:
        row = []
        for sign in ("positive", "negative"):
            row.append(
                [
                    float(features.get(f"layer{layer}_{sign}_{family}_coverage", 0.0))
                    for family in CONCENTRATION_FAMILIES
                ]
            )
        values.append(row)
    return {
        "version": 1,
        "layers": layers,
        "signs": ["positive", "negative"],
        "families": list(CONCENTRATION_FAMILIES),
        "coverage_scaled": True,
        "values": values,
    }


def unpack_concentration_features(payload: dict[str, Any]) -> dict[str, float]:
    """Expand a compact concentration payload into named scalar features."""

    if "values" not in payload:
        return {str(key): float(value) for key, value in payload.items()}
    layers = [int(value) for value in payload.get("layers", [])]
    signs = [str(value) for value in payload.get("signs", [])]
    families = [str(value) for value in payload.get("families", [])]
    values = payload.get("values", [])
    output: dict[str, float] = {}
    for layer_position, layer in enumerate(layers):
        if layer_position >= len(values):
            break
        for sign_position, sign in enumerate(signs):
            if sign_position >= len(values[layer_position]):
                break
            row = values[layer_position][sign_position]
            for family_position, family in enumerate(families):
                if family_position < len(row):
                    output[f"layer{layer}_{sign}_{family}_coverage"] = float(row[family_position])
    return output


def concentration_route_risks(
    features: dict[str, float],
    *,
    family: str,
    coverage_scaled: bool = True,
) -> dict[str, float]:
    """Convert one concentration family into signed layer-route risks."""

    suffix = f"_{family}{'_coverage' if coverage_scaled else ''}"
    overlap_like = family == "uniform_overlap"
    risks: dict[str, float] = {}
    for name, value in features.items():
        if not name.endswith(suffix):
            continue
        base = name[: -len(suffix)]
        if base.endswith("_positive"):
            risks[base] = -float(value) if overlap_like else float(value)
        elif base.endswith("_negative"):
            risks[base] = float(value) if overlap_like else -float(value)
    return risks


def _normalize(values):
    values = values.float().clamp_min(0.0)
    total = values.sum()
    if float(total.item()) <= 1e-12:
        return values
    return values / total


def _top_fraction_mass(probabilities, fraction: float) -> float:
    count = int(probabilities.numel())
    if count <= 0:
        return 0.0
    top_k = max(1, min(count, int(math.ceil(float(fraction) * count))))
    return float(torch_topk_sum(probabilities, top_k))


def torch_topk_sum(probabilities, top_k: int) -> float:
    """Return the probability mass in the largest ``top_k`` entries."""

    import torch

    return torch.topk(probabilities, k=int(top_k)).values.sum().item()


__all__ = [
    "CONCENTRATION_FAMILIES",
    "concentration_record_from_score",
    "concentration_route_risks",
    "distribution_concentration",
    "evidence_concentration_features",
    "pack_concentration_features",
    "unpack_concentration_features",
]
