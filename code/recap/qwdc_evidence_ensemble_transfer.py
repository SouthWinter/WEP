"""Cross-dataset transfer for top-k QWDC evidence ensembles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, roc_auc
from recap.qwdc_evidence_ensemble_portfolio import (
    _candidate_top_ks,
    _ensemble_scores,
    _resolve_top_k,
    _select_ensemble_fit,
)
from recap.qwdc_fusion import default_betas
from recap.qwdc_global_fused_portfolio import _combine_standardized
from recap.qwdc_witness_route import _config_sort_key, read_feature_rows


def evidence_ensemble_transfer_report(
    groups: Sequence[tuple[str, str | Path]],
    *,
    top_k: int | None = None,
    top_k_rule: str = "select",
    top_k_candidates: Sequence[int] = (1, 2, 3, 5, 8, 13, 21, 36),
    betas: Sequence[float] | None = None,
    selection_metric: str = "error_average_precision",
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
        train_groups = [group for group in loaded if group["model"] == target["model"] and group["name"] != target["name"]]
        if train_groups:
            rows.append(
                _transfer_row(
                    target,
                    train_groups,
                    top_k=top_k,
                    top_k_rule=top_k_rule,
                    top_k_candidates=top_k_candidates,
                    betas=betas,
                    selection_metric=selection_metric,
                    training_scope="same_model_leave_dataset_out",
                )
            )
    return {
        "portfolio": "topk_evidence_ensemble_transfer",
        "selection_metric": selection_metric,
        "top_k_rule": top_k_rule if top_k is None else "fixed",
        "top_k": top_k,
        "top_k_candidates": [int(value) for value in top_k_candidates],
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


def write_evidence_ensemble_transfer_report(
    groups: Sequence[tuple[str, str | Path]],
    *,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    report = evidence_ensemble_transfer_report(groups, **kwargs)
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
    top_k: int | None,
    top_k_rule: str,
    top_k_candidates: Sequence[int],
    betas: Sequence[float] | None,
    selection_metric: str,
    training_scope: str,
) -> dict[str, Any]:
    train_rows = [row for group in train_groups for row in group["rows"] if row.get("layer_risks")]
    target_rows = [row for row in target["rows"] if row.get("layer_risks")]
    all_rows = [*train_rows, *target_rows]
    train_indices = list(range(len(train_rows)))
    target_indices = list(range(len(train_rows), len(all_rows)))
    labels = [float(row.get("error", 0.0)) for row in all_rows]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in all_rows]
    config_names = _shared_configs(train_rows, target_rows)
    if not train_rows or not target_rows or not config_names:
        return _empty_transfer_row(target, train_groups, training_scope=training_scope)

    resolved_k = _resolve_top_k(len(config_names), top_k=top_k, top_k_rule=top_k_rule)
    candidate_ks = _candidate_top_ks(len(config_names), top_k_candidates)
    selected_k, selected_configs, beta, train_metric, train_ap, train_auroc = _select_ensemble_fit(
        all_rows,
        labels,
        confidence,
        train_indices,
        config_names=config_names,
        top_k=resolved_k,
        candidate_ks=candidate_ks,
        betas=list(default_betas() if betas is None else betas),
        selection_metric=selection_metric,
    )
    train_ensemble = _ensemble_scores(all_rows, train_indices, train_indices, selected_configs)
    target_ensemble = _ensemble_scores(all_rows, train_indices, target_indices, selected_configs)
    fused = _combine_standardized(
        [confidence[index] for index in train_indices],
        train_ensemble,
        [confidence[index] for index in target_indices],
        target_ensemble,
        beta,
    )
    target_labels = [labels[index] for index in target_indices]
    target_conf = [confidence[index] for index in target_indices]
    confidence_ap = average_precision(target_labels, target_conf)
    transfer_ap = average_precision(target_labels, fused)
    confidence_auroc = roc_auc(target_labels, target_conf)
    transfer_auroc = roc_auc(target_labels, fused)
    evidence_ap = average_precision(target_labels, target_ensemble)
    evidence_auroc = roc_auc(target_labels, target_ensemble)
    return {
        "target": target["name"],
        "target_model": target["model"],
        "target_dataset": target["dataset"],
        "training_scope": training_scope,
        "train_groups": [group["name"] for group in train_groups],
        "num_train": len(train_rows),
        "num_test": len(target_rows),
        "num_configs": len(config_names),
        "selected_k": int(selected_k),
        "selected_configs": list(selected_configs),
        "selected_beta": float(beta),
        "selected_train_metric": float(train_metric),
        "selected_train_fused_ap": float(train_ap),
        "selected_train_fused_auroc": float(train_auroc),
        "error_rate": sum(target_labels) / len(target_labels) if target_labels else 0.0,
        "confidence_ap": confidence_ap,
        "evidence_ap": evidence_ap,
        "transfer_ap": transfer_ap,
        "ap_delta": transfer_ap - confidence_ap,
        "evidence_auroc": evidence_auroc,
        "confidence_auroc": confidence_auroc,
        "transfer_auroc": transfer_auroc,
        "auroc_delta": transfer_auroc - confidence_auroc,
    }


def _empty_transfer_row(target: dict[str, Any], train_groups: list[dict[str, Any]], *, training_scope: str) -> dict[str, Any]:
    return {
        "target": target["name"],
        "target_model": target["model"],
        "target_dataset": target["dataset"],
        "training_scope": training_scope,
        "train_groups": [group["name"] for group in train_groups],
        "num_train": 0,
        "num_test": len(target["rows"]),
        "num_configs": 0,
        "selected_k": 0,
        "selected_configs": [],
        "selected_beta": 0.0,
        "selected_train_metric": 0.0,
        "selected_train_fused_ap": 0.0,
        "selected_train_fused_auroc": 0.0,
        "error_rate": 0.0,
        "confidence_ap": 0.0,
        "evidence_ap": 0.0,
        "transfer_ap": 0.0,
        "ap_delta": 0.0,
        "evidence_auroc": 0.0,
        "confidence_auroc": 0.0,
        "transfer_auroc": 0.0,
        "auroc_delta": 0.0,
    }


def _shared_configs(train_rows: list[dict[str, Any]], target_rows: list[dict[str, Any]]) -> list[str]:
    train = {key for row in train_rows for key in row.get("layer_risks", {})}
    target = {key for row in target_rows for key in row.get("layer_risks", {})}
    return sorted(train & target, key=_config_sort_key)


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
                "positive_auroc_delta_count": sum(1 for row in scoped if row["auroc_delta"] > 0.0),
            }
        )
    return out


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Cross-Dataset Evidence-Ensemble Transfer",
        "",
        f"- Selection metric: `{report.get('selection_metric')}`",
        f"- Top-k rule: `{report.get('top_k_rule')}`",
        "",
        "## Scope Summary",
        "",
        "| Training scope | Targets | Mean ΔAP | Mean ΔAUROC | Positive ΔAP | Positive ΔAUROC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.get("by_scope", []):
        lines.append(
            "| {training_scope} | {num_targets} | {mean_ap_delta:+.3f} | {mean_auroc_delta:+.3f} | {positive_ap_delta_count} | {positive_auroc_delta_count} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Per Target",
            "",
            "| Target | Train groups | k | Beta | Confidence AP | Evidence AP | Transfer AP | ΔAP | ΔAUROC |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report.get("rows", []):
        lines.append(
            "| {target} | {train_groups} | {selected_k} | {selected_beta:.2f} | {confidence_ap:.3f} | {evidence_ap:.3f} | {transfer_ap:.3f} | {ap_delta:+.3f} | {auroc_delta:+.3f} |".format(
                target=row["target"],
                train_groups=", ".join(row["train_groups"]),
                selected_k=row["selected_k"],
                selected_beta=row["selected_beta"],
                confidence_ap=row["confidence_ap"],
                evidence_ap=row["evidence_ap"],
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
            "- Routes and beta are selected only on source datasets from the same backbone.",
            "- Target labels are used only for evaluation.",
            "- Raw layer routes are not transferred across different backbones because layer ids are not semantically aligned.",
            "",
        ]
    )
    return "\n".join(lines)


def _model_from_name(name: str) -> str:
    return name.split("-", 1)[0] if "-" in name else name


def _dataset_from_name(name: str) -> str:
    return name.split("-", 1)[1] if "-" in name else ""


def _mean(values: Sequence[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
