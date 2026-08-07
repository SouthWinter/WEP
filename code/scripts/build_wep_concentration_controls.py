#!/usr/bin/env python3
"""Evaluate simple evidence-concentration controls under WEP's grouped protocol."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recap.metrics import average_precision, roc_auc
from recap.qwdc_evidence_concentration import (
    concentration_record_from_score,
    concentration_route_risks,
    unpack_concentration_features,
)
from recap.qwdc_evidence_ensemble_portfolio import (
    _bootstrap_samples,
    _ensemble_scores,
    _select_beta,
    _select_ensemble_fit,
    evidence_ensemble_portfolio_analysis,
)
from recap.qwdc_global_fused_portfolio import _percentile_ci, _split_fold
from recap.qwdc_witness_route import _combine_standardized, _config_sort_key, extract_feature_row


FAMILIES = (
    "uniform_overlap",
    "tv",
    "entropy_concentration",
    "gini",
    "top10",
    "top20",
)


def read_route_features(path: Path) -> dict[str, dict[str, float]]:
    output = {}
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id", index))
            risks = {
                str(key): float(value)
                for key, value in row.get("layer_risks", {}).items()
            }
            output[sample_id] = risks
    return output


def read_control_rows(
    path: Path,
    *,
    residual_features: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            logits = [float(value) for value in record.get("candidate_logits", [])]
            if len(logits) < 2:
                continue
            pred_index = max(range(len(logits)), key=logits.__getitem__)
            ordered = sorted(logits, reverse=True)
            labels = [str(value) for value in record.get("candidate_labels", [])]
            target = str(record.get("target_answer", "")).lower()
            correct = bool(
                record.get(
                    "correct",
                    labels and pred_index < len(labels) and labels[pred_index].lower() == target,
                )
            )
            features = record.get("qwdc_evidence_concentration")
            if isinstance(features, dict) and features:
                features = unpack_concentration_features(features)
            else:
                features = concentration_record_from_score(record)
            witness_risks = {}
            question_residual_risks = {}
            wep_risks = {}
            if record.get("qwdc_per_layer_normalized_visual_evidence"):
                witness_risks = {
                    str(key): float(value)
                    for key, value in extract_feature_row(record)["layer_risks"].items()
                    if key != "original"
                }
            if residual_features is not None:
                wep_risks = residual_features.get(
                    str(record.get("sample_id", index)),
                    {},
                )
                question_residual_risks = {
                    key: value
                    for key, value in wep_risks.items()
                    if key.startswith(("contrast_", "residual_"))
                }
            image_group = str(record.get("image", record.get("image_id", "")))
            if not image_group:
                raise ValueError(f"{path}: row {index} has no image identifier")
            rows.append(
                {
                    "sample_id": str(record.get("sample_id", index)),
                    "image_group": image_group,
                    "error": 0.0 if correct else 1.0,
                    "confidence_risk": -(ordered[0] - ordered[1]),
                    "concentration": {str(key): float(value) for key, value in features.items()},
                    "witness_risks": witness_risks,
                    "question_residual_risks": question_residual_risks,
                    "wep_risks": wep_risks,
                }
            )
    return rows


def route_rows(rows: Sequence[dict[str, Any]], family: str) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": row["sample_id"],
            "image_group": row["image_group"],
            "error": row["error"],
            "confidence_risk": row["confidence_risk"],
            "layer_risks": concentration_route_risks(
                row["concentration"],
                family=family,
                coverage_scaled=True,
            ),
        }
        for row in rows
    ]


def combined_route_rows(
    rows: Sequence[dict[str, Any]],
    families: Sequence[str],
    *,
    include_question_residual: bool,
) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        risks: dict[str, float] = {}
        global_risks = concentration_route_risks(
            row["concentration"],
            family="uniform_overlap",
            coverage_scaled=True,
        )
        for family in families:
            family_risks = concentration_route_risks(
                row["concentration"],
                family=family,
                coverage_scaled=True,
            )
            for name, value in family_risks.items():
                risks[f"{family}_{name}"] = float(value)
        if include_question_residual:
            stored_residuals = row.get("question_residual_risks", {})
            if stored_residuals:
                for name, value in stored_residuals.items():
                    risks[f"question_{name}"] = float(value)
            else:
                for name, witness_value in row.get("witness_risks", {}).items():
                    if name in global_risks:
                        risks[f"question_residual_{name}"] = float(witness_value) - float(global_risks[name])
        output.append(
            {
                "sample_id": row["sample_id"],
                "image_group": row["image_group"],
                "error": row["error"],
                "confidence_risk": row["confidence_risk"],
                "layer_risks": risks,
            }
        )
    return output


def joint_wep_geometry_route_rows(
    rows: Sequence[dict[str, Any]],
    *,
    geometry_family: str,
) -> list[dict[str, Any]]:
    """Place provenance and geometry routes in one selectable portfolio."""

    output = []
    for row in rows:
        risks = {
            f"wep_{name}": float(value)
            for name, value in row.get("wep_risks", {}).items()
        }
        geometry = concentration_route_risks(
            row["concentration"],
            family=geometry_family,
            coverage_scaled=True,
        )
        risks.update(
            {
                f"geometry_{geometry_family}_{name}": float(value)
                for name, value in geometry.items()
            }
        )
        output.append(
            {
                "sample_id": row["sample_id"],
                "image_group": row["image_group"],
                "error": row["error"],
                "confidence_risk": row["confidence_risk"],
                "layer_risks": risks,
            }
        )
    return output


def joint_wep_geometry_portfolio_scores(
    rows: list[dict[str, Any]],
    *,
    geometry_family: str,
    folds: int,
    seed: int,
) -> dict[str, Any]:
    return _portfolio_scores(
        joint_wep_geometry_route_rows(rows, geometry_family=geometry_family),
        folds=folds,
        seed=seed,
    )


def select_wep_route_risks(
    row: dict[str, Any],
    prefixes: Sequence[str] | None = None,
) -> dict[str, float]:
    risks = row["wep_risks"]
    if prefixes is None:
        return risks
    return {
        name: value
        for name, value in risks.items()
        if name.startswith(tuple(prefixes))
    }


def nested_branch_selected_portfolio_scores(
    rows: list[dict[str, Any]],
    *,
    geometry_family: str,
    folds: int,
    seed: int,
    wep_route_prefixes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Select the WEP or geometry route family by inner grouped OOF AP."""

    branch_rows = {
        "wep": [
            {
                "sample_id": row["sample_id"],
                "image_group": row["image_group"],
                "error": row["error"],
                "confidence_risk": row["confidence_risk"],
                "layer_risks": select_wep_route_risks(
                    row,
                    wep_route_prefixes,
                ),
            }
            for row in rows
        ],
        "geometry": route_rows(rows, geometry_family),
    }
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    scores = [0.0] * len(rows)
    fold_details = []
    candidate_ks = (1, 2, 3, 5, 8, 13, 21, 36)
    betas = [round(-3.0 + 0.25 * index, 6) for index in range(25)]
    for fold in range(folds):
        train, test = _split_fold(
            rows,
            fold=fold,
            seed=seed,
            folds=folds,
            key_field="image_group",
        )
        inner_metrics = {}
        for branch_name, full_branch_rows in branch_rows.items():
            inner_rows = [full_branch_rows[index] for index in train]
            inner_report = evidence_ensemble_portfolio_analysis(
                inner_rows,
                top_k_rule="select",
                top_k_candidates=candidate_ks,
                folds=3,
                seed=seed + 1009 + fold,
                selection_metric="error_average_precision",
                include_scores=False,
                fold_key="image_group",
            )
            inner_methods = {item["name"]: item for item in inner_report["methods"]}
            inner_metrics[branch_name] = float(
                inner_methods["ensemble_fused"]["error_average_precision"]
            )
        selected_branch = max(
            ("wep", "geometry"),
            key=lambda name: (inner_metrics[name], name == "wep"),
        )
        selected_rows = branch_rows[selected_branch]
        config_names = sorted(
            {key for row in selected_rows for key in row["layer_risks"]},
            key=_config_sort_key,
        )
        top_k, configs, beta, train_metric, train_ap, train_auroc = _select_ensemble_fit(
            selected_rows,
            labels,
            confidence,
            train,
            config_names=config_names,
            top_k=0,
            candidate_ks=[value for value in candidate_ks if value <= len(config_names)],
            betas=betas,
            selection_metric="error_average_precision",
        )
        train_ensemble = _ensemble_scores(selected_rows, train, train, configs)
        test_ensemble = _ensemble_scores(selected_rows, train, test, configs)
        test_fused = _combine_standardized(
            [confidence[index] for index in train],
            train_ensemble,
            [confidence[index] for index in test],
            test_ensemble,
            beta,
        )
        for index, value in zip(test, test_fused):
            scores[index] = float(value)
        fold_details.append(
            {
                "fold": fold,
                "selected_branch": selected_branch,
                "inner_ap": inner_metrics,
                "top_k": top_k,
                "configs": configs,
                "beta": beta,
                "train_metric": train_metric,
                "train_ap": train_ap,
                "train_auroc": train_auroc,
            }
        )
    return {
        "scores": scores,
        "ap": average_precision(labels, scores),
        "auroc": roc_auc(labels, scores),
        "folds": fold_details,
    }


def portfolio_scores(rows: list[dict[str, Any]], family: str, *, folds: int, seed: int) -> dict[str, Any]:
    return _portfolio_scores(route_rows(rows, family), folds=folds, seed=seed)


def combined_portfolio_scores(
    rows: list[dict[str, Any]],
    families: Sequence[str],
    *,
    include_question_residual: bool,
    folds: int,
    seed: int,
) -> dict[str, Any]:
    return _portfolio_scores(
        combined_route_rows(
            rows,
            families,
            include_question_residual=include_question_residual,
        ),
        folds=folds,
        seed=seed,
    )


def _portfolio_scores(feature_rows: list[dict[str, Any]], *, folds: int, seed: int) -> dict[str, Any]:
    report = evidence_ensemble_portfolio_analysis(
        feature_rows,
        top_k_rule="select",
        top_k_candidates=(1, 2, 3, 5, 8, 13, 21, 36),
        folds=folds,
        seed=seed,
        selection_metric="error_average_precision",
        include_scores=True,
        fold_key="image_group",
    )
    methods = {item["name"]: item for item in report["methods"]}
    return {
        "scores": [float(item["ensemble_fused"]) for item in report.pop("score_rows")],
        "ap": float(methods["ensemble_fused"]["error_average_precision"]),
        "auroc": float(methods["ensemble_fused"]["error_auroc"]),
        "top_k_counts": report.get("top_k_counts", []),
        "config_counts": report.get("config_counts", []),
        "beta_counts": report.get("beta_counts", []),
    }


def two_branch_portfolio_scores(
    rows: list[dict[str, Any]],
    *,
    geometry_family: str,
    folds: int,
    seed: int,
    gammas: Sequence[float] = (0.5,),
) -> dict[str, Any]:
    """Fuse separately selected WEP and geometry portfolios with two scalars."""

    wep_rows = [
        {
            "sample_id": row["sample_id"],
            "image_group": row["image_group"],
            "error": row["error"],
            "confidence_risk": row["confidence_risk"],
            "layer_risks": row["wep_risks"],
        }
        for row in rows
    ]
    geometry_rows = route_rows(rows, geometry_family)
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    fused_scores = [0.0] * len(rows)
    fold_details = []
    candidate_ks = (1, 2, 3, 5, 8, 13, 21, 36)
    for fold in range(folds):
        train, test = _split_fold(
            rows,
            fold=fold,
            seed=seed,
            folds=folds,
            key_field="image_group",
        )
        branch_train = []
        branch_test = []
        selected = {}
        for branch_name, branch_rows in (("wep", wep_rows), ("geometry", geometry_rows)):
            config_names = sorted(
                {key for row in branch_rows for key in row["layer_risks"]},
                key=_config_sort_key,
            )
            fit = _select_ensemble_fit(
                branch_rows,
                labels,
                confidence,
                train,
                config_names=config_names,
                top_k=0,
                candidate_ks=[value for value in candidate_ks if value <= len(config_names)],
                betas=[round(-3.0 + 0.25 * index, 6) for index in range(25)],
                selection_metric="error_average_precision",
            )
            _, configs, _, _, _, _ = fit
            branch_train.append(_ensemble_scores(branch_rows, train, train, configs))
            branch_test.append(_ensemble_scores(branch_rows, train, test, configs))
            selected[branch_name] = configs
        standardized_train = []
        standardized_test = []
        for train_scores, test_scores in zip(branch_train, branch_test):
            center = statistics.mean(train_scores)
            scale = statistics.pstdev(train_scores)
            if scale < 1e-8:
                scale = 1.0
            standardized_train.append([(value - center) / scale for value in train_scores])
            standardized_test.append([(value - center) / scale for value in test_scores])
        best = None
        for gamma in gammas:
            mixed_train = [
                float(gamma) * standardized_train[0][position]
                + (1.0 - float(gamma)) * standardized_train[1][position]
                for position in range(len(train))
            ]
            beta_fit = _select_beta(
                labels,
                confidence,
                train,
                mixed_train,
                betas=[round(-3.0 + 0.25 * index, 6) for index in range(25)],
                selection_metric="error_average_precision",
            )
            beta, train_metric, train_ap, train_auroc = beta_fit
            candidate = (train_metric, -abs(float(gamma) - 0.5), float(gamma), beta_fit)
            if best is None or candidate > best:
                best = candidate
        assert best is not None
        _, __, gamma, beta_fit = best
        beta, train_metric, train_ap, train_auroc = beta_fit
        mean_train = [
            gamma * standardized_train[0][position]
            + (1.0 - gamma) * standardized_train[1][position]
            for position in range(len(train))
        ]
        mean_test = [
            gamma * standardized_test[0][position]
            + (1.0 - gamma) * standardized_test[1][position]
            for position in range(len(test))
        ]
        test_fused = _combine_standardized(
            [confidence[index] for index in train],
            mean_train,
            [confidence[index] for index in test],
            mean_test,
            beta,
        )
        for index, value in zip(test, test_fused):
            fused_scores[index] = float(value)
        fold_details.append(
            {
                "fold": fold,
                "beta": beta,
                "gamma_wep": gamma,
                "train_metric": train_metric,
                "train_ap": train_ap,
                "train_auroc": train_auroc,
                "selected": selected,
            }
        )
    return {
        "scores": fused_scores,
        "ap": average_precision(labels, fused_scores),
        "auroc": roc_auc(labels, fused_scores),
        "folds": fold_details,
    }


def logistic_scores(
    rows: Sequence[dict[str, Any]],
    families: Sequence[str],
    *,
    folds: int,
    seed: int,
) -> list[float]:
    labels = np.asarray([int(row["error"] > 0.5) for row in rows], dtype=np.int64)
    matrix = np.asarray(
        [
            [
                float(row["confidence_risk"]),
                *_summary_features(row["concentration"], families),
            ]
            for row in rows
        ],
        dtype=np.float64,
    )
    scores = np.zeros(len(rows), dtype=np.float64)
    for fold in range(folds):
        train, test = _split_fold(
            list(rows),
            fold=fold,
            seed=seed,
            folds=folds,
            key_field="image_group",
        )
        if not test:
            continue
        if not train or len(set(labels[train].tolist())) < 2:
            scores[test] = matrix[test, 0]
            continue
        train_x = matrix[train]
        test_x = matrix[test]
        mean = train_x.mean(axis=0)
        std = train_x.std(axis=0)
        std[std < 1e-8] = 1.0
        train_x = (train_x - mean) / std
        test_x = (test_x - mean) / std
        model = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            solver="liblinear",
            random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(train_x, labels[train])
        scores[test] = model.predict_proba(test_x)[:, 1]
    return scores.tolist()


def _summary_features(features: dict[str, float], families: Sequence[str]) -> list[float]:
    output = []
    for family in families:
        for sign in ("positive", "negative"):
            suffix = f"_{sign}_{family}_coverage"
            values = [float(value) for key, value in features.items() if key.endswith(suffix)]
            output.extend(_stats(values))
    for sign in ("positive", "negative"):
        suffix = f"_{sign}_mass_coverage"
        values = [float(value) for key, value in features.items() if key.endswith(suffix)]
        output.extend(_stats(values))
    return output


def _stats(values: Sequence[float]) -> list[float]:
    if not values:
        return [0.0, 0.0, 0.0, 0.0]
    mean = statistics.mean(values)
    variance = statistics.mean((value - mean) ** 2 for value in values)
    return [mean, min(values), max(values), math.sqrt(variance)]


def evaluate(
    rows: list[dict[str, Any]],
    *,
    folds: int,
    seed: int,
    num_bootstrap: int,
    method_set: str = "full",
    store_scores: bool = False,
) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_risk"]) for row in rows]
    methods: dict[str, dict[str, Any]] = {
        "confidence": {
            "scores": confidence,
            "ap": average_precision(labels, confidence),
            "auroc": roc_auc(labels, confidence),
        }
    }
    if method_set == "entropy":
        methods["entropy_concentration_portfolio"] = portfolio_scores(
            rows,
            "entropy_concentration",
            folds=folds,
            seed=seed,
        )
    if method_set == "full":
        for family in FAMILIES:
            methods[f"{family}_portfolio"] = portfolio_scores(
                rows,
                family,
                folds=folds,
                seed=seed,
            )
            scores = logistic_scores(rows, (family,), folds=folds, seed=seed)
            methods[f"{family}_lr"] = {
                "scores": scores,
                "ap": average_precision(labels, scores),
                "auroc": roc_auc(labels, scores),
            }
        methods["geometry_portfolio"] = combined_portfolio_scores(
            rows,
            FAMILIES,
            include_question_residual=False,
            folds=folds,
            seed=seed,
        )
        if all(
            row.get("question_residual_risks") or row.get("witness_risks")
            for row in rows
        ):
            methods["geometry_plus_residual_portfolio"] = combined_portfolio_scores(
                rows,
                FAMILIES,
                include_question_residual=True,
                folds=folds,
                seed=seed,
            )
    if all(row.get("wep_risks") for row in rows):
        if method_set in {"full", "unified"}:
            methods["joint_wep_entropy_route_portfolio"] = joint_wep_geometry_portfolio_scores(
                rows,
                geometry_family="entropy_concentration",
                folds=folds,
                seed=seed,
            )
        if method_set == "full":
            methods["wep_plus_entropy_portfolio"] = two_branch_portfolio_scores(
                rows,
                geometry_family="entropy_concentration",
                folds=folds,
                seed=seed,
            )
        if method_set in {"full", "unified"}:
            methods["adaptive_wep_plus_entropy_portfolio"] = two_branch_portfolio_scores(
                rows,
                geometry_family="entropy_concentration",
                folds=folds,
                seed=seed,
                gammas=(0.0, 0.25, 0.5, 0.75, 1.0),
            )
        if method_set in {"full", "nested"}:
            methods["nested_branch_selected_portfolio"] = nested_branch_selected_portfolio_scores(
                rows,
                geometry_family="entropy_concentration",
                folds=folds,
                seed=seed,
            )
    if method_set == "full":
        all_scores = logistic_scores(rows, FAMILIES, folds=folds, seed=seed)
        methods["all_concentration_lr"] = {
            "scores": all_scores,
            "ap": average_precision(labels, all_scores),
            "auroc": roc_auc(labels, all_scores),
        }

    samples, num_groups = _bootstrap_samples(
        rows,
        num_bootstrap=num_bootstrap,
        seed=seed + 2027,
        key_field="image_group",
    )
    base_ap = methods["confidence"]["ap"]
    base_auroc = methods["confidence"]["auroc"]
    output_methods = []
    score_rows = None
    for name, method in methods.items():
        scores = method.pop("scores")
        if store_scores and name == "nested_branch_selected_portfolio":
            score_rows = [
                {
                    "sample_id": row["sample_id"],
                    "image_group": row["image_group"],
                    "error": labels[index],
                    "confidence_risk": confidence[index],
                    "wep_risk": float(scores[index]),
                }
                for index, row in enumerate(rows)
            ]
        ap_deltas = []
        auroc_deltas = []
        for sample in samples:
            sample_labels = [labels[index] for index in sample]
            if len(set(sample_labels)) < 2:
                continue
            sample_base = [confidence[index] for index in sample]
            sample_scores = [scores[index] for index in sample]
            ap_deltas.append(
                average_precision(sample_labels, sample_scores)
                - average_precision(sample_labels, sample_base)
            )
            auroc_deltas.append(
                roc_auc(sample_labels, sample_scores)
                - roc_auc(sample_labels, sample_base)
            )
        output_methods.append(
            {
                "name": name,
                "ap": method["ap"],
                "delta_ap": method["ap"] - base_ap,
                "delta_ap_ci95": _percentile_ci(ap_deltas),
                "auroc": method["auroc"],
                "delta_auroc": method["auroc"] - base_auroc,
                "delta_auroc_ci95": _percentile_ci(auroc_deltas),
                **{key: value for key, value in method.items() if key not in {"ap", "auroc"}},
            }
        )
    output = {
        "num_samples": len(rows),
        "num_images": num_groups,
        "error_rate": statistics.mean(labels),
        "folds": folds,
        "seed": seed,
        "num_bootstrap": num_bootstrap,
        "methods": output_methods,
    }
    if score_rows is not None:
        output["score_rows"] = score_rows
    return output


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Evidence Concentration Controls",
        "",
        "All learned controls use image-grouped out-of-fold evaluation. Intervals use paired image-cluster bootstrap.",
        "",
    ]
    for cell in report["cells"]:
        lines.extend(
            [
                f"## {cell['name']}",
                "",
                f"`n={cell['num_samples']}`, images={cell['num_images']}, error rate={cell['error_rate']:.3f}.",
                "",
                "| Method | AP | dAP [95% CI] | AUROC | dAUROC |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for method in sorted(cell["methods"], key=lambda row: row["ap"], reverse=True):
            lines.append(
                f"| {method['name']} | {method['ap']:.3f} | {method['delta_ap']:+.3f} "
                f"[{method['delta_ap_ci95'][0]:+.3f}, {method['delta_ap_ci95'][1]:+.3f}] | "
                f"{method['auroc']:.3f} | {method['delta_auroc']:+.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def parse_score_spec(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.stem, path
    name, path = value.split("=", 1)
    return name.strip(), Path(path.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", action="append", required=True, help="NAME=score.jsonl; repeatable")
    parser.add_argument(
        "--residual-features",
        action="append",
        default=[],
        help="Optional NAME=feature.jsonl with frozen question-residual routes.",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/wep_concentration_controls")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-bootstrap", type=int, default=500)
    parser.add_argument(
        "--store-scores",
        action="store_true",
        help="Write compact nested OOF scores as NAME_scores.jsonl.",
    )
    parser.add_argument(
        "--method-set",
        choices=("full", "unified", "nested", "entropy"),
        default="full",
        help="Choose the full control set, fast fusion variants, or nested route-family selection.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    residual_specs = dict(parse_score_spec(spec) for spec in args.residual_features)
    cells = []
    for spec in args.scores:
        name, path = parse_score_spec(spec)
        if not path.is_absolute():
            path = ROOT / path
        print(f"[concentration] reading {name}: {path}", flush=True)
        residual_path = residual_specs.get(name)
        residuals = None
        if residual_path is not None:
            if not residual_path.is_absolute():
                residual_path = ROOT / residual_path
            residuals = read_route_features(residual_path)
        rows = read_control_rows(path, residual_features=residuals)
        result = {
            "name": name,
            "scores": str(path),
            **evaluate(
                rows,
                folds=args.folds,
                seed=args.seed,
                num_bootstrap=args.num_bootstrap,
                method_set=args.method_set,
                store_scores=args.store_scores,
            ),
        }
        score_rows = result.pop("score_rows", None)
        if score_rows is not None:
            score_path = args.output_dir / f"{name}_scores.jsonl"
            with score_path.open("w", encoding="utf-8") as handle:
                for row in score_rows:
                    handle.write(json.dumps(row) + "\n")
        cells.append(result)
        cell_path = args.output_dir / f"{name}.json"
        cell_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        best = max(result["methods"], key=lambda row: row["ap"])
        print(
            f"[concentration] {name}: confidence={result['methods'][0]['ap']:.4f}, "
            f"best={best['name']} {best['ap']:.4f} ({best['delta_ap']:+.4f})",
            flush=True,
        )
    report = {"protocol": "image_grouped_oof", "families": FAMILIES, "cells": cells}
    (args.output_dir / "concentration_controls.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "concentration_controls.md").write_text(
        markdown(report),
        encoding="utf-8",
    )
    print(args.output_dir / "concentration_controls.md")


if __name__ == "__main__":
    main()
