"""Witness-layer routing analyses for QWDC internal evidence."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_fusion import default_betas


def parse_ints(text: str | None) -> list[int] | None:
    values = [int(value.strip()) for value in str(text or "").split(",") if value.strip()]
    return values or None


def extract_feature_rows_from_scores(
    scores_path: str | Path,
    output_path: str | Path,
    *,
    layers: Sequence[int] | None = None,
    contradiction_weight: float = 1.0,
) -> dict[str, Any]:
    """Stream full QWDC score records into compact per-layer risk features."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    config_names: set[str] = set()
    with Path(scores_path).open("r", encoding="utf-8") as source, output.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            row = extract_feature_row(
                json.loads(line),
                layers=layers,
                contradiction_weight=contradiction_weight,
            )
            config_names.update(row["layer_risks"])
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return {
        "scores": str(scores_path),
        "output": str(output_path),
        "num_samples": count,
        "num_configs": len(config_names),
        "configs": sorted(config_names, key=_config_sort_key),
    }


def extract_feature_row(
    record: dict[str, Any],
    *,
    layers: Sequence[int] | None = None,
    contradiction_weight: float = 1.0,
) -> dict[str, Any]:
    """Extract compact confidence and per-layer witness risks from one score row."""

    import torch

    logits = [float(value) for value in record.get("candidate_logits", [])]
    if len(logits) < 2:
        raise ValueError("Feature extraction requires at least two candidate logits")
    pred_index = max(range(len(logits)), key=logits.__getitem__)
    ordered = sorted(logits, reverse=True)
    confidence_risk = -(ordered[0] - ordered[1])

    labels = [str(value) for value in record.get("candidate_labels", [])]
    target = str(record.get("target_answer", "")).lower()
    correct = bool(record.get("correct", labels and labels[pred_index].lower() == target))
    group = str(record.get("amber_category", record.get("pope_split", record.get("relation", record.get("base_relation", "")))))

    layer_risks: dict[str, float] = {}
    groundedness = record.get("qwdc_groundedness") or []
    if pred_index < len(groundedness):
        layer_risks["original"] = -float(groundedness[pred_index])

    compact_layer_risks = record.get("qwdc_layer_risks")
    if isinstance(compact_layer_risks, dict):
        allowed = {int(layer) for layer in layers} if layers is not None else None
        for name, value in compact_layer_risks.items():
            if allowed is not None and name != "original":
                layer = _layer_number_from_config(name)
                if layer is None or layer not in allowed:
                    continue
            layer_risks[str(name)] = float(value)
        selected_layers = []
    else:
        if "qwdc_per_layer_normalized_visual_evidence" in record:
            selected_layers = list(layers) if layers is not None else [int(layer) for layer in record.get("qwdc_layer_indices", [])]
        else:
            selected_layers = []

    layer_indices = [int(layer) for layer in record.get("qwdc_layer_indices", [])]
    if selected_layers:
        per_layer = torch.tensor(record["qwdc_per_layer_normalized_visual_evidence"], dtype=torch.float32)
        coverage = float(record.get("qwdc_coverage", [1.0] * len(logits))[pred_index])
        subject = _normalized_nonnegative_tensor(record["qwdc_subject_witness"])
        obj = _normalized_nonnegative_tensor(record["qwdc_object_witness"])
        positions = []
        used_layers = []
        for layer in selected_layers:
            if int(layer) in layer_indices:
                positions.append(layer_indices.index(int(layer)))
                used_layers.append(int(layer))
        if positions:
            visual = per_layer[positions, pred_index, :]
            positive_risks, negative_risks = _canonical_signed_route_risks(
                visual,
                coverage=coverage,
                subject=subject,
                obj=obj,
            )
            for layer, pos_risk, neg_risk in zip(used_layers, positive_risks.tolist(), negative_risks.tolist()):
                layer_risks[f"layer{layer}_positive"] = float(pos_risk)
                layer_risks[f"layer{layer}_negative"] = float(neg_risk)

    row = {
        "sample_id": str(record.get("sample_id", "")),
        "group": group,
        "correct": correct,
        "error": 0.0 if correct else 1.0,
        "confidence_risk": float(confidence_risk),
        "confidence_margin": float(-confidence_risk),
        "pred_answer": labels[pred_index] if labels else "",
        "target_answer": target,
        "layer_risks": layer_risks,
    }
    hidden_features = record.get("qwdc_hidden_probe_features")
    if isinstance(hidden_features, list) and hidden_features:
        row.update(
            {
                "hidden_probe_features": [float(value) for value in hidden_features],
                "hidden_probe_layers": [int(value) for value in record.get("qwdc_hidden_probe_layers", [])],
                "hidden_probe_dim_per_layer": int(record.get("qwdc_hidden_probe_dim_per_layer", 0)),
                "hidden_probe_seed": int(record.get("qwdc_hidden_probe_seed", 0)),
                "hidden_probe_candidate_margins": [
                    [float(value) for value in layer]
                    for layer in record.get("qwdc_hidden_probe_candidate_margins", [])
                ],
            }
        )
        context_features = record.get("qwdc_hidden_probe_context_features")
        if isinstance(context_features, list) and context_features:
            row.update(
                {
                    "hidden_probe_context_streams": [
                        str(value)
                        for value in record.get("qwdc_hidden_probe_context_streams", [])
                    ],
                    "hidden_probe_context_features": [
                        float(value) for value in context_features
                    ],
                }
            )
    return row


def route_analysis(
    rows: list[dict[str, Any]],
    *,
    betas: Sequence[float] | None = None,
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    review_budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    high_confidence_fractions: Sequence[float] = (0.3, 0.5),
) -> dict[str, Any]:
    """Held-out layer/sign and fusion routing from compact witness features."""

    usable = [row for row in rows if row.get("layer_risks")]
    if not usable:
        return {"num_samples": 0, "folds": [], "global": {}, "group_aware": {}}
    betas = list(default_betas() if betas is None else betas)
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)

    global_eval = _heldout_route(
        usable,
        config_names=config_names,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        group_aware=False,
    )
    group_eval = _heldout_route(
        usable,
        config_names=config_names,
        betas=betas,
        folds=folds,
        seed=seed,
        selection_metric=selection_metric,
        group_aware=True,
    )

    return {
        "num_samples": len(usable),
        "error_rate": mean([float(row["error"]) for row in usable]),
        "fold_count": int(folds),
        "selection_metric": selection_metric,
        "num_configs": len(config_names),
        "configs": config_names,
        "global": _route_report(global_eval, review_budgets=review_budgets),
        "group_aware": _route_report(group_eval, review_budgets=review_budgets),
        "high_confidence": _high_confidence_reports(global_eval, fractions=high_confidence_fractions, review_budgets=review_budgets),
        "by_group": _by_group_reports(group_eval, review_budgets=review_budgets),
    }


def _heldout_route(
    rows: list[dict[str, Any]],
    *,
    config_names: list[str],
    betas: list[float],
    folds: int,
    seed: int,
    selection_metric: str,
    group_aware: bool,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    qwdc = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    selected_config = [""] * len(rows)
    selected_beta = [0.0] * len(rows)
    folds_out = []

    for fold in range(int(folds)):
        train_indices = []
        test_indices = []
        for index, row in enumerate(rows):
            bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
            (test_indices if bucket == fold else train_indices).append(index)
        if not train_indices or not test_indices:
            continue

        if group_aware:
            groups = sorted({str(rows[index].get("group", "")) for index in train_indices + test_indices})
            fold_groups = []
            for group in groups:
                train_group = [index for index in train_indices if str(rows[index].get("group", "")) == group]
                test_group = [index for index in test_indices if str(rows[index].get("group", "")) == group]
                if not test_group:
                    continue
                selector_train = train_group or train_indices
                selected = _select_config_and_beta(rows, selector_train, config_names=config_names, betas=betas, selection_metric=selection_metric)
                _apply_selection(rows, selector_train, test_group, selected, qwdc, fused, selected_config, selected_beta)
                fold_groups.append({"group": group, "num_train": len(selector_train), "num_test": len(test_group), **selected})
            folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), "groups": fold_groups})
        else:
            selected = _select_config_and_beta(rows, train_indices, config_names=config_names, betas=betas, selection_metric=selection_metric)
            _apply_selection(rows, train_indices, test_indices, selected, qwdc, fused, selected_config, selected_beta)
            folds_out.append({"fold": fold, "num_train": len(train_indices), "num_test": len(test_indices), **selected})

    return {
        "rows": rows,
        "labels": labels,
        "confidence": confidence,
        "qwdc": qwdc,
        "fused": fused,
        "selected_config": selected_config,
        "selected_beta": selected_beta,
        "folds": folds_out,
    }


def _select_config_and_beta(
    rows: list[dict[str, Any]],
    train_indices: list[int],
    *,
    config_names: list[str],
    betas: list[float],
    selection_metric: str,
) -> dict[str, Any]:
    labels = [float(rows[index]["error"]) for index in train_indices]
    confidence = [float(rows[index]["confidence_risk"]) for index in train_indices]

    best_config: dict[str, Any] | None = None
    best_qwdc: list[float] = []
    for config in config_names:
        qwdc = [_risk_for_config(rows[index], config) for index in train_indices]
        metrics = _risk_metrics(labels, qwdc)
        metric_value = _selection_value(metrics, labels, qwdc, selection_metric)
        candidate = {
            "selected_config": config,
            "selected_train_metric": float(metric_value),
            "selected_train_qwdc_auroc": metrics["error_auroc"],
            "selected_train_qwdc_ap": metrics["error_average_precision"],
        }
        if best_config is None or (candidate["selected_train_metric"], candidate["selected_train_qwdc_ap"]) > (
            best_config["selected_train_metric"],
            best_config["selected_train_qwdc_ap"],
        ):
            best_config = candidate
            best_qwdc = qwdc
    if best_config is None:
        raise ValueError("No valid witness route config was selected")

    best_beta: dict[str, Any] | None = None
    for beta in betas:
        fused = _combine_standardized(confidence, best_qwdc, confidence, best_qwdc, float(beta))
        metrics = _risk_metrics(labels, fused)
        metric_value = _selection_value(metrics, labels, fused, selection_metric)
        candidate = {
            **best_config,
            "selected_beta": float(beta),
            "selected_train_fused_metric": float(metric_value),
            "selected_train_fused_auroc": metrics["error_auroc"],
            "selected_train_fused_ap": metrics["error_average_precision"],
        }
        if best_beta is None or (candidate["selected_train_fused_metric"], candidate["selected_train_fused_ap"]) > (
            best_beta["selected_train_fused_metric"],
            best_beta["selected_train_fused_ap"],
        ):
            best_beta = candidate
    if best_beta is None:
        raise ValueError("No valid fusion beta was selected")
    return best_beta


def _apply_selection(
    rows: list[dict[str, Any]],
    train_indices: list[int],
    test_indices: list[int],
    selected: dict[str, Any],
    qwdc_out: list[float],
    fused_out: list[float],
    selected_config_out: list[str],
    selected_beta_out: list[float],
) -> None:
    config = str(selected["selected_config"])
    beta = float(selected["selected_beta"])
    train_conf = [float(rows[index]["confidence_risk"]) for index in train_indices]
    train_qwdc = [_risk_for_config(rows[index], config) for index in train_indices]
    test_conf = [float(rows[index]["confidence_risk"]) for index in test_indices]
    test_qwdc = [_risk_for_config(rows[index], config) for index in test_indices]
    test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
    for index, q_score, f_score in zip(test_indices, test_qwdc, test_fused):
        qwdc_out[index] = float(q_score)
        fused_out[index] = float(f_score)
        selected_config_out[index] = config
        selected_beta_out[index] = beta


def _route_report(eval_result: dict[str, Any], *, review_budgets: Sequence[float]) -> dict[str, Any]:
    labels = eval_result["labels"]
    confidence = eval_result["confidence"]
    qwdc = eval_result["qwdc"]
    fused = eval_result["fused"]
    return {
        "folds": eval_result["folds"],
        "selection_counts": _counts(eval_result["selected_config"]),
        "beta_counts": _counts([str(beta) for beta in eval_result["selected_beta"]]),
        "methods": [
            {"name": "confidence", **_full_risk_metrics(labels, confidence, review_budgets=review_budgets)},
            {"name": "qwdc", **_full_risk_metrics(labels, qwdc, review_budgets=review_budgets)},
            {"name": "fused", **_full_risk_metrics(labels, fused, review_budgets=review_budgets)},
        ],
        "deltas_vs_confidence": _deltas_vs_confidence(labels, confidence, qwdc, fused),
    }


def _high_confidence_reports(
    eval_result: dict[str, Any],
    *,
    fractions: Sequence[float],
    review_budgets: Sequence[float],
) -> list[dict[str, Any]]:
    rows = eval_result["rows"]
    labels = eval_result["labels"]
    confidence = eval_result["confidence"]
    qwdc = eval_result["qwdc"]
    fused = eval_result["fused"]
    order = sorted(range(len(rows)), key=lambda index: float(rows[index].get("confidence_margin", 0.0)), reverse=True)
    reports = []
    for fraction in fractions:
        count = max(1, min(len(order), int(math.ceil(len(order) * float(fraction)))))
        indices = order[:count]
        sub_labels = [labels[index] for index in indices]
        reports.append(
            {
                "fraction": float(fraction),
                "num_samples": count,
                "error_rate": mean(sub_labels),
                "methods": [
                    {"name": "confidence", **_full_risk_metrics(sub_labels, [confidence[index] for index in indices], review_budgets=review_budgets)},
                    {"name": "qwdc", **_full_risk_metrics(sub_labels, [qwdc[index] for index in indices], review_budgets=review_budgets)},
                    {"name": "fused", **_full_risk_metrics(sub_labels, [fused[index] for index in indices], review_budgets=review_budgets)},
                ],
            }
        )
    return reports


def _by_group_reports(eval_result: dict[str, Any], *, review_budgets: Sequence[float]) -> list[dict[str, Any]]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(eval_result["rows"]):
        groups.setdefault(str(row.get("group", "")), []).append(index)
    reports = []
    for group, indices in sorted(groups.items()):
        labels = [eval_result["labels"][index] for index in indices]
        if not labels:
            continue
        confidence = [eval_result["confidence"][index] for index in indices]
        qwdc = [eval_result["qwdc"][index] for index in indices]
        fused = [eval_result["fused"][index] for index in indices]
        reports.append(
            {
                "group": group,
                "num_samples": len(indices),
                "error_rate": mean(labels),
                "confidence": _risk_metrics(labels, confidence),
                "qwdc": _risk_metrics(labels, qwdc),
                "fused": _risk_metrics(labels, fused),
                "fused_minus_confidence_auroc": roc_auc(labels, fused) - roc_auc(labels, confidence),
                "top_risk": {
                    "confidence": _top_risk(labels, confidence, review_budgets),
                    "qwdc": _top_risk(labels, qwdc, review_budgets),
                    "fused": _top_risk(labels, fused, review_budgets),
                },
            }
        )
    return sorted(reports, key=lambda row: row["fused_minus_confidence_auroc"], reverse=True)


def _risk_for_config(row: dict[str, Any], config: str) -> float:
    risks = row.get("layer_risks", {})
    if config in risks:
        return float(risks[config])
    if "original" in risks:
        return float(risks["original"])
    return 0.0


def _risk_metrics(labels: list[float], scores: list[float]) -> dict[str, float]:
    return {"error_auroc": roc_auc(labels, scores), "error_average_precision": average_precision(labels, scores)}


def _full_risk_metrics(labels: list[float], scores: list[float], *, review_budgets: Sequence[float]) -> dict[str, Any]:
    return {**_risk_metrics(labels, scores), "top_risk": _top_risk(labels, scores, review_budgets)}


def _top_risk(labels: list[float], scores: list[float], budgets: Sequence[float]) -> list[dict[str, float]]:
    total_errors = sum(1 for label in labels if label > 0.5)
    rows = []
    for budget in budgets:
        count = max(1, min(len(labels), int(math.ceil(len(labels) * float(budget)))))
        selected = [label for _, label in sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)[:count]]
        precision = mean(selected)
        rows.append(
            {
                "budget": float(budget),
                "num_reviewed": count,
                "precision": precision,
                "recall": sum(1 for label in selected if label > 0.5) / total_errors if total_errors else 0.0,
            }
        )
    return rows


def _selection_value(metrics: dict[str, float], labels: list[float], scores: list[float], selection_metric: str) -> float:
    if selection_metric in metrics:
        return float(metrics[selection_metric])
    if selection_metric.startswith("top_") and selection_metric.endswith("_precision"):
        text = selection_metric[len("top_") : -len("_precision")]
        budget = float(text) / 100.0 if text.isdigit() else float(text)
        return _top_risk(labels, scores, [budget])[0]["precision"]
    raise ValueError(f"Unknown selection metric: {selection_metric}")


def _combine_standardized(
    train_confidence: list[float],
    train_qwdc: list[float],
    eval_confidence: list[float],
    eval_qwdc: list[float],
    beta: float,
) -> list[float]:
    conf_mean, conf_std = _mean_std(train_confidence)
    qwdc_mean, qwdc_std = _mean_std(train_qwdc)
    return [
        (conf - conf_mean) / conf_std + float(beta) * ((q - qwdc_mean) / qwdc_std)
        for conf, q in zip(eval_confidence, eval_qwdc)
    ]


def _mean_std(values: list[float]) -> tuple[float, float]:
    center = mean(values)
    variance = mean([(value - center) ** 2 for value in values])
    std = variance ** 0.5
    return center, std if std > 1e-8 else 1.0


def _deltas_vs_confidence(labels: list[float], confidence: list[float], qwdc: list[float], fused: list[float]) -> list[dict[str, float]]:
    conf = _risk_metrics(labels, confidence)
    rows = []
    for name, scores in (("qwdc", qwdc), ("fused", fused)):
        metrics = _risk_metrics(labels, scores)
        rows.append(
            {
                "name": name,
                "error_auroc_delta": metrics["error_auroc"] - conf["error_auroc"],
                "error_average_precision_delta": metrics["error_average_precision"] - conf["error_average_precision"],
            }
        )
    return rows


def _counts(values: Sequence[str]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda k: (-counts[k], k))]


def _fold_bucket(key: str, *, seed: int, folds: int) -> int:
    digest = hashlib.md5(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % int(folds)


def _normalized_nonnegative_tensor(values: Any):
    import torch

    tensor = torch.tensor(values, dtype=torch.float32).clamp_min(0.0)
    return tensor / tensor.sum().clamp_min(1e-8)


def _signed_groundedness(visual, *, coverage: float, subject, obj, contradiction_weight: float):
    positive_risk, negative_risk = _canonical_signed_route_risks(
        visual,
        coverage=coverage,
        subject=subject,
        obj=obj,
    )
    return -positive_risk - float(contradiction_weight) * negative_risk


def _canonical_signed_route_risks(visual, *, coverage: float, subject, obj):
    """Return the paper's supportive and contradictory route risks."""

    import torch

    positive = visual.clamp_min(0.0)
    positive = positive / positive.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    negative = (-visual).clamp_min(0.0)
    negative = negative / negative.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    subject_support = torch.minimum(positive, subject[None, :]).sum(dim=-1)
    object_support = torch.minimum(positive, obj[None, :]).sum(dim=-1)
    subject_contradiction = torch.minimum(negative, subject[None, :]).sum(dim=-1)
    object_contradiction = torch.minimum(negative, obj[None, :]).sum(dim=-1)
    scale = float(coverage)
    supportive_risk = -scale * torch.minimum(subject_support, object_support)
    contradictory_risk = scale * torch.maximum(subject_contradiction, object_contradiction)
    return supportive_risk, contradictory_risk


def _config_sort_key(name: str) -> tuple[int, int, str]:
    if name == "original":
        return (-1, -1, name)
    if name.startswith("layer"):
        rest = name[len("layer") :]
        number = ""
        for char in rest:
            if char.isdigit():
                number += char
            else:
                break
        return (0, int(number or 0), name)
    return (1, 0, name)


def _layer_number_from_config(name: str) -> int | None:
    if not name.startswith("layer"):
        return None
    rest = name[len("layer") :]
    number = ""
    for char in rest:
        if char.isdigit():
            number += char
        else:
            break
    return int(number) if number else None


def read_feature_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_report(path: str | Path, report: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
