"""Candidate-contrastive witness margin features for yes/no QWDC runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.qwdc_answer_contrast_dual_queue import answer_contrast_dual_queue_analysis
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import _config_sort_key, read_feature_rows, route_analysis, write_report


def extract_candidate_contrast_rows(
    input_path: str | Path,
    output_path: str | Path,
    *,
    families: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Stream QWDC score rows into compact candidate-contrast features.

    Existing compact runs usually contain only aggregate candidate
    groundedness. Future runs may additionally contain
    ``qwdc_candidate_layer_groundedness`` for layer-local contrast.
    """

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    count = 0
    skipped = 0
    configs: set[str] = set()
    with Path(input_path).open("r", encoding="utf-8") as source, tmp.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            row = candidate_contrast_row(json.loads(line), families=families)
            if row is None:
                skipped += 1
                continue
            configs.update(row.get("layer_risks", {}))
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    tmp.replace(output)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "num_samples": count,
        "num_skipped": skipped,
        "num_configs": len(configs),
        "configs": sorted(configs, key=_contrast_sort_key),
        "families": list(families) if families is not None else None,
    }


def candidate_contrast_row(record: dict[str, Any], *, families: Sequence[str] | None = None) -> dict[str, Any] | None:
    labels = [str(value).lower() for value in record.get("candidate_labels", [])]
    indices = _yes_no_indices(labels)
    if indices is None:
        return None
    yes_index, no_index = indices
    logits = [float(value) for value in record.get("candidate_logits", [])]
    if max(yes_index, no_index) >= len(logits):
        return None

    pred_index = max(range(len(logits)), key=logits.__getitem__)
    pred = labels[pred_index]
    target = str(record.get("target_answer", "")).lower()
    correct = bool(record.get("correct", pred == target))
    ordered = sorted(logits, reverse=True)
    confidence_margin = ordered[0] - ordered[1] if len(ordered) >= 2 else 0.0
    logit_margin = logits[yes_index] - logits[no_index]
    pred_sign = 1.0 if pred == "yes" else -1.0 if pred == "no" else (1.0 if logit_margin >= 0.0 else -1.0)

    layer_groundedness = _candidate_groundedness_by_config(record)
    if not layer_groundedness:
        return None

    layer_risks: dict[str, float] = {}
    original_margin = 0.0
    original_alignment = 0.0
    original_logit_witness_product = 0.0
    for config, values in sorted(layer_groundedness.items(), key=lambda item: _config_sort_key(item[0])):
        if max(yes_index, no_index, pred_index) >= len(values):
            continue
        yes_grounded = float(values[yes_index])
        no_grounded = float(values[no_index])
        witness_margin = yes_grounded - no_grounded
        pred_grounded = float(values[pred_index])
        other_grounded = no_grounded if pred == "yes" else yes_grounded
        pred_alignment = pred_sign * witness_margin
        logit_witness_product = logit_margin * witness_margin
        if config == "original":
            original_margin = witness_margin
            original_alignment = pred_alignment
            original_logit_witness_product = logit_witness_product
        _add_margin_features(
            layer_risks,
            config=config,
            pred=pred,
            witness_margin=witness_margin,
            pred_alignment=pred_alignment,
            pred_grounded=pred_grounded,
            other_grounded=other_grounded,
            logit_witness_product=logit_witness_product,
            confidence_margin=confidence_margin,
        )
    if families is not None:
        allowed = {str(value) for value in families}
        layer_risks = {name: value for name, value in layer_risks.items() if name.split("::", 1)[0] in allowed}

    group = str(record.get("amber_category", record.get("pope_split", record.get("relation", record.get("base_relation", "")))))
    return {
        "sample_id": str(record.get("sample_id", "")),
        "group": group,
        "correct": correct,
        "error": 0.0 if correct else 1.0,
        "confidence_risk": -float(confidence_margin),
        "confidence_margin": float(confidence_margin),
        "pred_answer": pred,
        "target_answer": target,
        "candidate_contrast_logit_margin_yes_minus_no": float(logit_margin),
        "candidate_contrast_original_witness_margin_yes_minus_no": float(original_margin),
        "candidate_contrast_original_pred_alignment": float(original_alignment),
        "candidate_contrast_original_logit_witness_product": float(original_logit_witness_product),
        "layer_risks": layer_risks,
    }


def candidate_contrast_analysis(
    rows: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "top_10_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    high_confidence_fractions: Sequence[float] = (0.3, 0.5),
) -> dict[str, Any]:
    """Evaluate global and pred-split candidate-contrast witness routing."""

    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "global_route": {}, "dual_queue": {}}
    betas = list(default_betas() if betas is None else betas)
    global_route = route_analysis(
        usable,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        review_budgets=review_budgets,
        high_confidence_fractions=high_confidence_fractions,
    )
    dual_queue = answer_contrast_dual_queue_analysis(
        usable,
        no_prefixes=("omission::", "margin::", "disagreement::", "logit_conflict::", "confident_conflict::"),
        yes_prefixes=("fabrication::", "margin::", "disagreement::", "logit_conflict::", "confident_conflict::"),
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        review_budgets=review_budgets,
    )
    return {
        "num_samples": len(usable),
        "selection_metric": selection_metric,
        "global_route": global_route["global"],
        "group_aware_route": global_route["group_aware"],
        "high_confidence": global_route["high_confidence"],
        "dual_queue": dual_queue,
    }


def run_candidate_contrast_analysis(
    *,
    features_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    report = candidate_contrast_analysis(read_feature_rows(features_path), **kwargs)
    report["features"] = str(features_path)
    write_report(output_path, report)
    return report


def _candidate_groundedness_by_config(record: dict[str, Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    candidate_layer = record.get("qwdc_candidate_layer_groundedness")
    if isinstance(candidate_layer, dict):
        for config, values in candidate_layer.items():
            if isinstance(values, list):
                out[str(config)] = [float(value) for value in values]
    groundedness = record.get("qwdc_groundedness")
    if isinstance(groundedness, list):
        out.setdefault("original", [float(value) for value in groundedness])
    return out


def _add_margin_features(
    risks: dict[str, float],
    *,
    config: str,
    pred: str,
    witness_margin: float,
    pred_alignment: float,
    pred_grounded: float,
    other_grounded: float,
    logit_witness_product: float,
    confidence_margin: float,
) -> None:
    risks[f"margin::{config}"] = -float(pred_alignment)
    risks[f"disagreement::{config}"] = max(0.0, -float(pred_alignment))
    risks[f"logit_conflict::{config}"] = -float(logit_witness_product)
    risks[f"confident_conflict::{config}"] = max(0.0, float(confidence_margin)) * max(0.0, -float(pred_alignment))
    risks[f"weak_vote::{config}"] = -abs(float(witness_margin))
    risks[f"pred_support::{config}"] = -float(pred_grounded)
    risks[f"other_support::{config}"] = float(other_grounded)
    risks[f"omission::{config}"] = float(witness_margin) if pred == "no" else 0.0
    risks[f"fabrication::{config}"] = -float(witness_margin) if pred == "yes" else 0.0
    risks[f"yes_support::{config}"] = float(witness_margin)
    risks[f"no_support::{config}"] = -float(witness_margin)


def _yes_no_indices(labels: list[str]) -> tuple[int, int] | None:
    try:
        return labels.index("yes"), labels.index("no")
    except ValueError:
        return None


def _contrast_sort_key(name: str) -> tuple[str, tuple[int, int, str]]:
    if "::" not in name:
        return ("", _config_sort_key(name))
    prefix, rest = name.split("::", 1)
    return (prefix, _config_sort_key(rest))
