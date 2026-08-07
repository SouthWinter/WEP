"""Cross-dataset confidence/QWDC fusion transfer analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.qwdc_confidence_fusion_report import (
    _combine_standardized,
    _extract_rows,
    _method_report,
    _select_beta,
    default_fusion_betas,
    parse_fusion_betas,
)


def build_cross_dataset_fusion_report(
    datasets: dict[str, list[dict[str, Any]]],
    *,
    betas: Sequence[float] | None = None,
    budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3),
    selection_metric: str = "ap",
) -> dict[str, Any]:
    betas = list(default_fusion_betas() if betas is None else betas)
    prepared = {name: _extract_rows(records) for name, records in datasets.items()}
    prepared = {name: rows for name, rows in prepared.items() if rows}
    pair_rows = []
    for train_name, train_rows in prepared.items():
        for test_name, test_rows in prepared.items():
            if train_name == test_name:
                continue
            pair_rows.append(
                _transfer_row(
                    train_name,
                    train_rows,
                    test_name,
                    test_rows,
                    betas=betas,
                    budgets=budgets,
                    selection_metric=selection_metric,
                )
            )
    loo_rows = []
    names = sorted(prepared)
    for test_name in names:
        train_rows = [row for name in names if name != test_name for row in prepared[name]]
        loo_rows.append(
            _transfer_row(
                "leave_one_out_except_" + test_name,
                train_rows,
                test_name,
                prepared[test_name],
                betas=betas,
                budgets=budgets,
                selection_metric=selection_metric,
            )
        )
    return {
        "datasets": {name: {"num_samples": len(rows), "error_rate": _error_rate(rows)} for name, rows in prepared.items()},
        "selection_metric": selection_metric,
        "betas": list(betas),
        "pairwise_transfer": pair_rows,
        "leave_one_dataset_out": loo_rows,
    }


def write_cross_dataset_fusion_report(
    *,
    score_paths: dict[str, str | Path],
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    datasets = {}
    for name, path in score_paths.items():
        rows = []
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        datasets[name] = rows
    report = build_cross_dataset_fusion_report(datasets, **kwargs)
    report["score_paths"] = {name: str(path) for name, path in score_paths.items()}
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _transfer_row(
    train_name: str,
    train_rows: list[dict[str, Any]],
    test_name: str,
    test_rows: list[dict[str, Any]],
    *,
    betas: Sequence[float],
    budgets: Sequence[float],
    selection_metric: str,
) -> dict[str, Any]:
    train_labels = [row["error"] for row in train_rows]
    train_conf = [row["confidence_risk"] for row in train_rows]
    train_qwdc = [row["qwdc_risk"] for row in train_rows]
    test_labels = [row["error"] for row in test_rows]
    test_conf = [row["confidence_risk"] for row in test_rows]
    test_qwdc = [row["qwdc_risk"] for row in test_rows]
    selected = _select_beta(
        train_labels,
        train_conf,
        train_qwdc,
        list(range(len(train_rows))),
        betas=betas,
        selection_metric=selection_metric,
    )
    fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, selected["beta"])
    confidence = _method_report("confidence", test_labels, test_conf, budgets=budgets)
    qwdc = _method_report("qwdc", test_labels, test_qwdc, budgets=budgets)
    fusion = _method_report("transferred_fusion", test_labels, fused, budgets=budgets)
    return {
        "train_dataset": train_name,
        "test_dataset": test_name,
        "selected_beta": float(selected["beta"]),
        "train_selected_ap": float(selected["ap"]),
        "train_selected_auroc": float(selected["auroc"]),
        "num_train": len(train_rows),
        "num_test": len(test_rows),
        "confidence_ap": confidence["error_average_precision"],
        "qwdc_ap": qwdc["error_average_precision"],
        "fusion_ap": fusion["error_average_precision"],
        "ap_delta": fusion["error_average_precision"] - confidence["error_average_precision"],
        "confidence_auroc": confidence["error_auroc"],
        "qwdc_auroc": qwdc["error_auroc"],
        "fusion_auroc": fusion["error_auroc"],
        "auroc_delta": fusion["error_auroc"] - confidence["error_auroc"],
        "top_risk_delta": [
            {
                "budget": float(f_item["budget"]),
                "precision": float(f_item["precision"]) - float(c_item["precision"]),
                "lift": float(f_item["lift"]) - float(c_item["lift"]),
            }
            for c_item, f_item in zip(confidence["top_risk"], fusion["top_risk"], strict=True)
        ],
    }


def _error_rate(rows: list[dict[str, Any]]) -> float:
    return sum(float(row["error"]) for row in rows) / len(rows)
