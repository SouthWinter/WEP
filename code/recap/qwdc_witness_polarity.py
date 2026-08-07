"""Polarity-balanced candidate-margin features for QWDC witness routing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.qwdc_witness_route import _config_sort_key, _normalized_nonnegative_tensor


def extract_polarity_feature_rows_from_scores(
    scores_path: str | Path,
    output_path: str | Path,
    *,
    layers: Sequence[int] | None = None,
    contradiction_weight: float = 1.0,
    save_candidate_scores: bool = True,
) -> dict[str, Any]:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(output.name + ".tmp")
    count = 0
    config_names: set[str] = set()
    with Path(scores_path).open("r", encoding="utf-8") as source, tmp_output.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            row = extract_polarity_feature_row(
                json.loads(line),
                layers=layers,
                contradiction_weight=contradiction_weight,
                save_candidate_scores=save_candidate_scores,
            )
            config_names.update(row["layer_risks"])
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    tmp_output.replace(output)
    return {
        "scores": str(scores_path),
        "output": str(output_path),
        "num_samples": count,
        "num_configs": len(config_names),
        "configs": sorted(config_names, key=_config_sort_key),
        "save_candidate_scores": bool(save_candidate_scores),
    }


def extract_polarity_feature_row(
    record: dict[str, Any],
    *,
    layers: Sequence[int] | None = None,
    contradiction_weight: float = 1.0,
    save_candidate_scores: bool = True,
) -> dict[str, Any]:
    import torch

    logits = [float(value) for value in record.get("candidate_logits", [])]
    labels = [str(value).lower() for value in record.get("candidate_labels", [])]
    if len(logits) < 2 or len(labels) != len(logits):
        raise ValueError("PB-QWDC feature extraction requires matching candidate labels and logits")
    pred_index = max(range(len(logits)), key=logits.__getitem__)
    alt_index = max([index for index in range(len(logits)) if index != pred_index], key=logits.__getitem__)
    ordered = sorted(logits, reverse=True)
    confidence_risk = -(ordered[0] - ordered[1])
    target = str(record.get("target_answer", "")).lower()
    correct = bool(record.get("correct", labels[pred_index] == target))
    group = str(record.get("amber_category", record.get("relation", record.get("base_relation", ""))))

    layer_scores: dict[str, list[float]] = {}
    groundedness = [float(value) for value in record.get("qwdc_groundedness") or []]
    if len(groundedness) == len(labels):
        layer_scores["original"] = groundedness

    layer_indices = [int(layer) for layer in record.get("qwdc_layer_indices", [])]
    selected_layers = list(layers) if layers is not None else layer_indices
    positions = []
    used_layers = []
    for layer in selected_layers:
        if int(layer) in layer_indices:
            positions.append(layer_indices.index(int(layer)))
            used_layers.append(int(layer))
    if positions:
        per_layer = torch.tensor(record["qwdc_per_layer_normalized_visual_evidence"], dtype=torch.float32)
        gates = torch.tensor(record["qwdc_layer_gates"], dtype=torch.float32)
        coverage = torch.tensor(record.get("qwdc_coverage", [1.0] * len(labels)), dtype=torch.float32)
        subject = _normalized_nonnegative_tensor(record["qwdc_subject_witness"])
        obj = _normalized_nonnegative_tensor(record["qwdc_object_witness"])
        visual = per_layer[positions, :, :] * gates[:, positions].transpose(0, 1).unsqueeze(-1)
        flat_visual = visual.reshape(len(positions) * len(labels), visual.shape[-1])
        flat_coverage = coverage.repeat(len(positions))
        positive = _signed_groundedness_matrix(
            flat_visual,
            coverage=flat_coverage,
            subject=subject,
            obj=obj,
            contradiction_weight=contradiction_weight,
        ).reshape(len(positions), len(labels))
        negative = _signed_groundedness_matrix(
            -flat_visual,
            coverage=flat_coverage,
            subject=subject,
            obj=obj,
            contradiction_weight=contradiction_weight,
        ).reshape(len(positions), len(labels))
        for row_index, layer in enumerate(used_layers):
            layer_scores[f"layer{layer}_positive"] = [float(value) for value in positive[row_index].tolist()]
            layer_scores[f"layer{layer}_negative"] = [float(value) for value in negative[row_index].tolist()]

    layer_risks = {
        config: float(scores[alt_index] - scores[pred_index])
        for config, scores in layer_scores.items()
        if pred_index < len(scores) and alt_index < len(scores)
    }
    candidate_scores = {}
    if save_candidate_scores:
        for index, label in enumerate(labels):
            candidate_scores[label] = {config: float(scores[index]) for config, scores in layer_scores.items() if index < len(scores)}

    return {
        "sample_id": str(record.get("sample_id", "")),
        "group": group,
        "correct": correct,
        "error": 0.0 if correct else 1.0,
        "confidence_risk": float(confidence_risk),
        "confidence_margin": float(-confidence_risk),
        "pred_answer": labels[pred_index],
        "alt_answer": labels[alt_index],
        "target_answer": target,
        "pred_index": pred_index,
        "alt_index": alt_index,
        "layer_risks": layer_risks,
        "candidate_layer_scores": candidate_scores,
    }


def _signed_groundedness_matrix(visual, *, coverage, subject, obj, contradiction_weight: float):
    import torch
    visual = visual / visual.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
    positive = visual.clamp_min(0.0)
    positive = positive / positive.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    negative = (-visual).clamp_min(0.0)
    negative = negative / negative.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    subject_overlap = torch.minimum(positive, subject[None, :]).sum(dim=-1)
    object_overlap = torch.minimum(positive, obj[None, :]).sum(dim=-1)
    subject_negative = torch.minimum(negative, subject[None, :]).sum(dim=-1)
    object_negative = torch.minimum(negative, obj[None, :]).sum(dim=-1)
    support = torch.minimum(subject_overlap, object_overlap)
    contradiction = torch.maximum(subject_negative, object_negative)
    return coverage * (support - float(contradiction_weight) * contradiction)
