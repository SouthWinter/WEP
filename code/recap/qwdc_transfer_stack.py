"""Transfer tests for supervised QWDC evidence stacking."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from recap.metrics import average_precision, roc_auc
from recap.qwdc_witness_route import _config_sort_key, read_feature_rows


def transfer_stack_report(
    groups: Sequence[tuple[str, str | Path]],
    *,
    logistic_c: float = 1.0,
) -> dict[str, Any]:
    loaded = [
        {
            "name": name,
            "model": _model_from_name(name),
            "dataset": _dataset_from_name(name),
            "rows": read_feature_rows(path),
            "features": str(path),
        }
        for name, path in groups
    ]
    rows = []
    for target in loaded:
        same_model_train = [group for group in loaded if group["model"] == target["model"] and group["name"] != target["name"]]
        if same_model_train:
            rows.append(
                _transfer_row(
                    target,
                    same_model_train,
                    feature_mode="all_layer",
                    training_scope="same_model_leave_dataset_out",
                    logistic_c=logistic_c,
                )
            )
        broad_train = [group for group in loaded if group["name"] != target["name"]]
        if broad_train:
            rows.append(
                _transfer_row(
                    target,
                    broad_train,
                    feature_mode="summary",
                    training_scope="all_other_groups_summary",
                    logistic_c=logistic_c,
                )
            )
    return {
        "logistic_c": float(logistic_c),
        "groups": [
            {
                "name": group["name"],
                "model": group["model"],
                "dataset": group["dataset"],
                "num_samples": len(group["rows"]),
                "features": group["features"],
            }
            for group in loaded
        ],
        "rows": rows,
        "by_scope": _by_scope(rows),
    }


def write_transfer_stack_report(
    groups: Sequence[tuple[str, str | Path]],
    *,
    output_path: str | Path,
    logistic_c: float = 1.0,
) -> dict[str, Any]:
    report = transfer_stack_report(groups, logistic_c=logistic_c)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_markdown(report), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary_path": str(output), "json_path": str(json_path), **report}


def _transfer_row(
    target: dict[str, Any],
    train_groups: list[dict[str, Any]],
    *,
    feature_mode: str,
    training_scope: str,
    logistic_c: float,
) -> dict[str, Any]:
    train_rows = [row for group in train_groups for row in group["rows"]]
    target_rows = target["rows"]
    labels = [float(row.get("error", 0.0)) for row in target_rows]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in target_rows]
    train_x, target_x = _matrices(train_rows, target_rows, feature_mode=feature_mode)
    train_y = np.asarray([float(row.get("error", 0.0)) for row in train_rows], dtype=np.int64)
    scores = _fit_predict(train_x, train_y, target_x, logistic_c=logistic_c)
    confidence_ap = average_precision(labels, confidence)
    transfer_ap = average_precision(labels, scores)
    confidence_auroc = roc_auc(labels, confidence)
    transfer_auroc = roc_auc(labels, scores)
    return {
        "target": target["name"],
        "target_model": target["model"],
        "target_dataset": target["dataset"],
        "training_scope": training_scope,
        "train_groups": [group["name"] for group in train_groups],
        "feature_mode": feature_mode,
        "num_train": len(train_rows),
        "num_test": len(target_rows),
        "error_rate": sum(labels) / len(labels) if labels else 0.0,
        "confidence_ap": confidence_ap,
        "transfer_ap": transfer_ap,
        "ap_delta": transfer_ap - confidence_ap,
        "confidence_auroc": confidence_auroc,
        "transfer_auroc": transfer_auroc,
        "auroc_delta": transfer_auroc - confidence_auroc,
    }


def _matrices(
    train_rows: list[dict[str, Any]],
    target_rows: list[dict[str, Any]],
    *,
    feature_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    if feature_mode == "all_layer":
        names = ["confidence_risk"] + sorted(
            {key for row in [*train_rows, *target_rows] for key in row.get("layer_risks", {})},
            key=_config_sort_key,
        )
        return (
            np.asarray([_all_layer_vector(row, names) for row in train_rows], dtype=np.float64),
            np.asarray([_all_layer_vector(row, names) for row in target_rows], dtype=np.float64),
        )
    if feature_mode == "summary":
        all_rows = [*train_rows, *target_rows]
        positive_names = sorted(
            {
                key
                for row in all_rows
                for key in row.get("layer_risks", {})
                if key.startswith("layer") and key.endswith("_positive")
            },
            key=_config_sort_key,
        )
        negative_names = sorted(
            {
                key
                for row in all_rows
                for key in row.get("layer_risks", {})
                if key.startswith("layer") and key.endswith("_negative")
            },
            key=_config_sort_key,
        )
        late_positive = positive_names[len(positive_names) // 2 :]
        late_negative = negative_names[len(negative_names) // 2 :]
        return (
            np.asarray([_summary_vector(row, late_positive=late_positive, late_negative=late_negative) for row in train_rows], dtype=np.float64),
            np.asarray([_summary_vector(row, late_positive=late_positive, late_negative=late_negative) for row in target_rows], dtype=np.float64),
        )
    raise ValueError(f"Unknown feature_mode: {feature_mode}")


def _fit_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    target_x: np.ndarray,
    *,
    logistic_c: float,
) -> list[float]:
    if train_x.size == 0 or target_x.size == 0 or len(set(train_y.tolist())) < 2:
        return [0.0 for _ in range(target_x.shape[0])]
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-8] = 1.0
    train_x = (train_x - mean) / std
    target_x = (target_x - mean) / std
    model = LogisticRegression(
        C=float(logistic_c),
        class_weight="balanced",
        max_iter=500,
        solver="liblinear",
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(train_x, train_y)
    return model.predict_proba(target_x)[:, 1].tolist()


def _all_layer_vector(row: dict[str, Any], names: list[str]) -> list[float]:
    layer_risks = row.get("layer_risks", {})
    values = []
    for name in names:
        if name == "confidence_risk":
            values.append(float(row.get("confidence_risk", 0.0)))
        else:
            values.append(float(layer_risks.get(name, 0.0)))
    return values


def _summary_vector(row: dict[str, Any], *, late_positive: list[str], late_negative: list[str]) -> list[float]:
    layer_risks = row.get("layer_risks", {})
    original = float(layer_risks.get("original", 0.0))
    all_values = [float(value) for key, value in layer_risks.items() if key != "original"]
    pos = [float(value) for key, value in layer_risks.items() if key.startswith("layer") and key.endswith("_positive")]
    neg = [float(value) for key, value in layer_risks.items() if key.startswith("layer") and key.endswith("_negative")]
    late_pos = [float(layer_risks.get(name, 0.0)) for name in late_positive]
    late_neg = [float(layer_risks.get(name, 0.0)) for name in late_negative]
    return [
        float(row.get("confidence_risk", 0.0)),
        original,
        *_stats(all_values),
        *_stats(pos),
        *_stats(neg),
        *_stats(late_pos),
        *_stats(late_neg),
    ]

def _stats(values: list[float]) -> list[float]:
    if not values:
        return [0.0, 0.0, 0.0, 0.0]
    total = sum(values)
    count = len(values)
    avg = total / count
    var = sum((value - avg) * (value - avg) for value in values) / count
    return [float(avg), float(max(values)), float(min(values)), float(math.sqrt(var))]


def _by_scope(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for scope in sorted({row["training_scope"] for row in rows}):
        scoped = [row for row in rows if row["training_scope"] == scope]
        out.append(
            {
                "training_scope": scope,
                "num_targets": len(scoped),
                "mean_ap_delta": _mean([row["ap_delta"] for row in scoped]),
                "mean_auroc_delta": _mean([row["auroc_delta"] for row in scoped]),
                "positive_ap_delta_count": sum(1 for row in scoped if row["ap_delta"] > 0.0),
            }
        )
    return out


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Transfer Linear Stack",
        "",
        f"- Logistic C: {report.get('logistic_c')}",
        "",
        "## Scope Summary",
        "",
        "| Training scope | Targets | Mean ΔAP | Mean ΔAUROC | Positive ΔAP count |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report.get("by_scope", []):
        lines.append(
            "| {training_scope} | {num_targets} | {mean_ap_delta:+.3f} | {mean_auroc_delta:+.3f} | {positive_ap_delta_count} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Per Target",
            "",
            "| Target | Scope | Feature mode | Train groups | Confidence AP | Transfer AP | ΔAP | ΔAUROC |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report.get("rows", []):
        lines.append(
            "| {target} | {training_scope} | {feature_mode} | {train_groups} | {confidence_ap:.3f} | {transfer_ap:.3f} | {ap_delta:+.3f} | {auroc_delta:+.3f} |".format(
                target=row["target"],
                training_scope=row["training_scope"],
                feature_mode=row["feature_mode"],
                train_groups=", ".join(row["train_groups"]),
                confidence_ap=row["confidence_ap"],
                transfer_ap=row["transfer_ap"],
                ap_delta=row["ap_delta"],
                auroc_delta=row["auroc_delta"],
            )
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `same_model_leave_dataset_out`: train on the other datasets from the same backbone and test on the held-out target dataset.",
            "- `all_other_groups_summary`: train on all other model/dataset groups using model-agnostic summary statistics instead of raw layer ids.",
            "",
        ]
    )
    return "\n".join(lines)


def _model_from_name(name: str) -> str:
    return name.split("-", 1)[0] if "-" in name else name


def _dataset_from_name(name: str) -> str:
    return name.split("-", 1)[1] if "-" in name else ""


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
