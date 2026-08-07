"""Artifact audits for QWDC witness-risk gains."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_feature_router import _split_fold
from recap.qwdc_witness_route import _combine_standardized, _config_sort_key, read_feature_rows
from recap.qwdc_witness_router_selection import _heldout_global, _heldout_selected_router


def build_artifact_audit(
    *,
    features_path: str | Path,
    router_report_path: str | Path,
    output_dir: str | Path,
    probes_path: str | Path | None = None,
    route: str = "selected_router",
    groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    rows = read_feature_rows(features_path)
    report = json.loads(Path(router_report_path).read_text(encoding="utf-8"))
    eval_result = _reconstruct_eval(rows, report, route=route)
    enriched = _enriched_rows(eval_result, probes_path=probes_path)
    audit_groups = list(groups or _default_groups(enriched))

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary_rows = _summary_rows(enriched, groups=audit_groups)
    prior_rows = _prior_baseline_rows(enriched, report)
    bin_rows = _confidence_bin_rows(enriched, groups=audit_groups)
    answer_rows = _answer_prior_rows(enriched, groups=audit_groups)
    layer_rows = _layer_rows(enriched, groups=audit_groups)
    case_rows = _case_rows(enriched, groups=audit_groups)

    _write_csv(output / "artifact_summary.csv", summary_rows)
    _write_csv(output / "prior_baselines.csv", prior_rows)
    _write_csv(output / "confidence_matched_bins.csv", bin_rows)
    _write_csv(output / "answer_prior_breakdown.csv", answer_rows)
    _write_csv(output / "selected_layer_distribution.csv", layer_rows)
    _write_csv(output / "top_risk_cases.csv", case_rows)
    (output / "QWDC_ARTIFACT_AUDIT.md").write_text(
        _markdown(summary_rows, prior_rows, bin_rows, answer_rows, layer_rows, case_rows),
        encoding="utf-8",
    )
    return {
        "output_dir": str(output),
        "summary_md": str(output / "QWDC_ARTIFACT_AUDIT.md"),
        "summary_csv": str(output / "artifact_summary.csv"),
        "prior_csv": str(output / "prior_baselines.csv"),
        "confidence_bins_csv": str(output / "confidence_matched_bins.csv"),
        "answer_prior_csv": str(output / "answer_prior_breakdown.csv"),
        "layer_csv": str(output / "selected_layer_distribution.csv"),
        "cases_csv": str(output / "top_risk_cases.csv"),
        "num_samples": len(enriched),
    }


def _reconstruct_eval(rows: list[dict[str, Any]], report: dict[str, Any], *, route: str) -> dict[str, Any]:
    usable = [row for row in rows if row.get("layer_risks")]
    config_names = sorted({name for row in usable for name in row.get("layer_risks", {})}, key=_config_sort_key)
    betas = default_betas()
    folds = int(report.get("fold_count", 5))
    seed = 0
    selection_metric = str(report.get("selection_metric", "error_average_precision"))
    config_selection_method = str(report.get("config_selection_method", "qwdc"))
    if route == "global":
        return _heldout_global(
            usable,
            config_names=config_names,
            betas=betas,
            folds=folds,
            seed=seed,
            selection_metric=selection_metric,
            config_selection_method=config_selection_method,
        )
    return _heldout_selected_router(
        usable,
        config_names=config_names,
        router_specs=list(report.get("router_specs", [])),
        betas=betas,
        folds=folds,
        inner_folds=int(report.get("inner_fold_count", 5)),
        seed=seed,
        selection_metric=selection_metric,
        config_selection_method=config_selection_method,
        router_selection_method=str(report.get("router_selection_method", "fused")),
        include_confidence_fallback=bool(report.get("include_confidence_fallback", False)),
        min_router_gain=float(report.get("min_router_gain", 0.05)),
        min_bucket_train=int(report.get("min_bucket_train", 100)),
        min_bucket_gain=float(report.get("min_bucket_gain", 0.0)),
        max_bucket_train_metric=float(report.get("max_bucket_train_metric", 0.995)),
        max_bucket_train_auroc=float(report.get("max_bucket_train_auroc", 0.995)),
    )


def _enriched_rows(eval_result: dict[str, Any], *, probes_path: str | Path | None) -> list[dict[str, Any]]:
    probe_lookup = _read_probe_lookup(probes_path)
    out = []
    rows = eval_result["rows"]
    for index, row in enumerate(rows):
        sample_id = str(row.get("sample_id", ""))
        probe = probe_lookup.get(sample_id, {})
        out.append(
            {
                **row,
                "index": index,
                "error": float(eval_result["labels"][index]),
                "confidence_score": float(eval_result["confidence"][index]),
                "qwdc_score": float(eval_result["qwdc"][index]),
                "fused_score": float(eval_result["fused"][index]),
                "selected_config": str(eval_result["selected_config"][index]),
                "selected_beta": float(eval_result["selected_beta"][index]),
                "selected_router": str(eval_result.get("selected_router", [""] * len(rows))[index]),
                "question": probe.get("question", ""),
                "image": probe.get("image", ""),
                "target_answer": str(row.get("target_answer", probe.get("target_answer", ""))).lower(),
                "pred_answer": str(row.get("pred_answer", "")).lower(),
            }
        )
    return out


def _read_probe_lookup(path: str | Path | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    probe_path = Path(path)
    if not probe_path.exists():
        return {}
    lookup = {}
    with probe_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                lookup[str(row.get("sample_id", ""))] = row
    return lookup


def _default_groups(rows: list[dict[str, Any]]) -> list[str]:
    counts: dict[str, int] = {}
    for row in rows:
        group = str(row.get("group", ""))
        counts[group] = counts.get(group, 0) + 1
    return [key for key, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:8]]


def _summary_rows(rows: list[dict[str, Any]], *, groups: Sequence[str]) -> list[dict[str, Any]]:
    out = [_metric_row("ALL", rows)]
    for group in groups:
        subset = [row for row in rows if str(row.get("group", "")) == str(group)]
        if subset:
            out.append(_metric_row(str(group), subset))
    return out


def _metric_row(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    confidence = [float(row["confidence_score"]) for row in rows]
    qwdc = [float(row["qwdc_score"]) for row in rows]
    fused = [float(row["fused_score"]) for row in rows]
    return {
        "group": name,
        "num_samples": len(rows),
        "error_rate": mean(labels),
        "confidence_auroc": roc_auc(labels, confidence),
        "confidence_ap": average_precision(labels, confidence),
        "qwdc_auroc": roc_auc(labels, qwdc),
        "qwdc_ap": average_precision(labels, qwdc),
        "fused_auroc": roc_auc(labels, fused),
        "fused_ap": average_precision(labels, fused),
        "fused_ap_delta": average_precision(labels, fused) - average_precision(labels, confidence),
        "fused_p@5": _precision_at(labels, fused, 0.05),
        "confidence_p@5": _precision_at(labels, confidence, 0.05),
        "fused_p@5_delta": _precision_at(labels, fused, 0.05) - _precision_at(labels, confidence, 0.05),
    }


def _prior_baseline_rows(rows: list[dict[str, Any]], report: dict[str, Any]) -> list[dict[str, Any]]:
    specs = [
        ("group", ("group",)),
        ("pred_answer", ("pred_answer",)),
        ("group+pred_answer", ("group", "pred_answer")),
        ("confidence_bin", ("confidence_bin",)),
        ("group+confidence_bin", ("group", "confidence_bin")),
        ("group+pred_answer+confidence_bin", ("group", "pred_answer", "confidence_bin")),
        ("selected_config", ("selected_config",)),
        ("group+selected_config", ("group", "selected_config")),
    ]
    binned = _assign_confidence_bins(rows, bins=5)
    labels = [float(row["error"]) for row in binned]
    base = {
        "confidence": [float(row["confidence_score"]) for row in binned],
        "qwdc": [float(row["qwdc_score"]) for row in binned],
        "fused": [float(row["fused_score"]) for row in binned],
    }
    out = []
    for name, scores in base.items():
        out.append(_score_summary("model", name, labels, scores))
    for name, keys in specs:
        scores = _heldout_prior_scores(binned, keys, folds=int(report.get("fold_count", 5)))
        out.append(_score_summary("prior", name, labels, scores))
        for aux_name in ("qwdc_score", "confidence_score"):
            combined, betas = _heldout_prior_fusion_scores(
                binned,
                keys,
                aux_name=aux_name,
                folds=int(report.get("fold_count", 5)),
            )
            row = _score_summary("prior+model", f"{name}+{aux_name.replace('_score', '')}", labels, combined)
            row["selected_betas"] = _counts_to_text(betas)
            row["ap_delta_vs_prior"] = row["error_average_precision"] - average_precision(labels, scores)
            out.append(row)
        triple, beta_pairs = _heldout_prior_confidence_qwdc_scores(
            binned,
            keys,
            folds=int(report.get("fold_count", 5)),
        )
        row = _score_summary("prior+confidence+qwdc", f"{name}+confidence+qwdc", labels, triple)
        row["selected_betas"] = _counts_to_text([f"c={c},q={q}" for c, q in beta_pairs])
        row["ap_delta_vs_prior"] = row["error_average_precision"] - average_precision(labels, scores)
        out.append(row)
    return sorted(out, key=lambda row: (-float(row["error_average_precision"]), row["kind"], row["name"]))


def _heldout_prior_scores(rows: list[dict[str, Any]], keys: Sequence[str], *, folds: int, seed: int = 0) -> list[float]:
    scores = [0.0] * len(rows)
    for fold in range(folds):
        train, test = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        global_rate = mean([float(rows[index]["error"]) for index in train])
        sums: dict[tuple[str, ...], float] = {}
        counts: dict[tuple[str, ...], int] = {}
        for index in train:
            key = tuple(str(rows[index].get(part, "")) for part in keys)
            sums[key] = sums.get(key, 0.0) + float(rows[index]["error"])
            counts[key] = counts.get(key, 0) + 1
        for index in test:
            key = tuple(str(rows[index].get(part, "")) for part in keys)
            scores[index] = sums.get(key, global_rate) / counts[key] if key in counts else global_rate
    return scores


def _heldout_prior_fusion_scores(
    rows: list[dict[str, Any]],
    keys: Sequence[str],
    *,
    aux_name: str,
    folds: int,
    seed: int = 0,
) -> tuple[list[float], list[float]]:
    scores = [0.0] * len(rows)
    selected_betas: list[float] = []
    betas = default_betas()
    for fold in range(folds):
        train, test = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        train_prior = _prior_scores_for_split(rows, keys, train_indices=train, eval_indices=train)
        test_prior = _prior_scores_for_split(rows, keys, train_indices=train, eval_indices=test)
        train_aux = [float(rows[index].get(aux_name, 0.0)) for index in train]
        test_aux = [float(rows[index].get(aux_name, 0.0)) for index in test]
        labels = [float(rows[index]["error"]) for index in train]
        beta = _select_beta(labels, train_prior, train_aux, betas)
        selected_betas.append(beta)
        combined = _combine_standardized(train_prior, train_aux, test_prior, test_aux, beta)
        for index, score in zip(test, combined):
            scores[index] = float(score)
    return scores, selected_betas


def _heldout_prior_confidence_qwdc_scores(
    rows: list[dict[str, Any]],
    keys: Sequence[str],
    *,
    folds: int,
    seed: int = 0,
) -> tuple[list[float], list[tuple[float, float]]]:
    scores = [0.0] * len(rows)
    selected_betas: list[tuple[float, float]] = []
    betas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    for fold in range(folds):
        train, test = _split_fold(rows, fold=fold, seed=seed, folds=folds)
        train_prior = _prior_scores_for_split(rows, keys, train_indices=train, eval_indices=train)
        test_prior = _prior_scores_for_split(rows, keys, train_indices=train, eval_indices=test)
        train_conf = [float(rows[index].get("confidence_score", 0.0)) for index in train]
        test_conf = [float(rows[index].get("confidence_score", 0.0)) for index in test]
        train_qwdc = [float(rows[index].get("qwdc_score", 0.0)) for index in train]
        test_qwdc = [float(rows[index].get("qwdc_score", 0.0)) for index in test]
        labels = [float(rows[index]["error"]) for index in train]
        beta_conf, beta_qwdc = _select_two_betas(labels, train_prior, train_conf, train_qwdc, betas)
        selected_betas.append((beta_conf, beta_qwdc))
        combined = _combine_three_standardized(
            train_prior,
            train_conf,
            train_qwdc,
            test_prior,
            test_conf,
            test_qwdc,
            beta_conf=beta_conf,
            beta_qwdc=beta_qwdc,
        )
        for index, score in zip(test, combined):
            scores[index] = float(score)
    return scores, selected_betas


def _prior_scores_for_split(
    rows: list[dict[str, Any]],
    keys: Sequence[str],
    *,
    train_indices: list[int],
    eval_indices: list[int],
) -> list[float]:
    global_rate = mean([float(rows[index]["error"]) for index in train_indices])
    sums: dict[tuple[str, ...], float] = {}
    counts: dict[tuple[str, ...], int] = {}
    for index in train_indices:
        key = tuple(str(rows[index].get(part, "")) for part in keys)
        sums[key] = sums.get(key, 0.0) + float(rows[index]["error"])
        counts[key] = counts.get(key, 0) + 1
    out = []
    for index in eval_indices:
        key = tuple(str(rows[index].get(part, "")) for part in keys)
        out.append(sums.get(key, global_rate) / counts[key] if key in counts else global_rate)
    return out


def _select_beta(labels: list[float], prior: list[float], aux: list[float], betas: Sequence[float]) -> float:
    best_beta = 0.0
    best_ap = -1.0
    for beta in betas:
        scores = _combine_standardized(prior, aux, prior, aux, float(beta))
        ap = average_precision(labels, scores)
        if ap > best_ap:
            best_ap = ap
            best_beta = float(beta)
    return best_beta


def _select_two_betas(
    labels: list[float],
    prior: list[float],
    confidence: list[float],
    qwdc: list[float],
    betas: Sequence[float],
) -> tuple[float, float]:
    best = (0.0, 0.0)
    best_ap = -1.0
    prior_z = _standardize(prior, prior)
    confidence_z = _standardize(confidence, confidence)
    qwdc_z = _standardize(qwdc, qwdc)
    for beta_conf in betas:
        for beta_qwdc in betas:
            scores = [
                prior_score + float(beta_conf) * conf_score + float(beta_qwdc) * qwdc_score
                for prior_score, conf_score, qwdc_score in zip(prior_z, confidence_z, qwdc_z)
            ]
            ap = average_precision(labels, scores)
            if ap > best_ap:
                best_ap = ap
                best = (float(beta_conf), float(beta_qwdc))
    return best


def _combine_three_standardized(
    train_prior: list[float],
    train_confidence: list[float],
    train_qwdc: list[float],
    eval_prior: list[float],
    eval_confidence: list[float],
    eval_qwdc: list[float],
    *,
    beta_conf: float,
    beta_qwdc: float,
) -> list[float]:
    prior_z = _standardize(train_prior, eval_prior)
    confidence_z = _standardize(train_confidence, eval_confidence)
    qwdc_z = _standardize(train_qwdc, eval_qwdc)
    return [
        prior + float(beta_conf) * confidence + float(beta_qwdc) * qwdc
        for prior, confidence, qwdc in zip(prior_z, confidence_z, qwdc_z)
    ]


def _standardize(train_values: list[float], eval_values: list[float]) -> list[float]:
    center = mean(train_values)
    variance = mean([(value - center) ** 2 for value in train_values])
    scale = variance**0.5
    if scale <= 1e-8:
        scale = 1.0
    return [(value - center) / scale for value in eval_values]


def _score_summary(kind: str, name: str, labels: list[float], scores: list[float]) -> dict[str, Any]:
    return {
        "kind": kind,
        "name": name,
        "error_auroc": roc_auc(labels, scores),
        "error_average_precision": average_precision(labels, scores),
        "precision_at_1pct": _precision_at(labels, scores, 0.01),
        "precision_at_5pct": _precision_at(labels, scores, 0.05),
        "precision_at_10pct": _precision_at(labels, scores, 0.10),
    }


def _counts_to_text(values: Sequence[Any]) -> str:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return "; ".join(f"{key}:{counts[key]}" for key in sorted(counts, key=lambda item: (-counts[item], item)))


def _confidence_bin_rows(rows: list[dict[str, Any]], *, groups: Sequence[str], bins: int = 10) -> list[dict[str, Any]]:
    binned = _assign_confidence_bins(rows, bins=bins)
    out = []
    for group in ["ALL", *groups]:
        subset = binned if group == "ALL" else [row for row in binned if str(row.get("group", "")) == str(group)]
        for bin_index in range(bins):
            part = [row for row in subset if int(row["confidence_bin"]) == bin_index]
            if len(part) < 10:
                continue
            labels = [float(row["error"]) for row in part]
            out.append(
                {
                    "group": group,
                    "confidence_bin": bin_index,
                    "bin_reading": "0=lowest confidence margin, higher=more confident",
                    "num_samples": len(part),
                    "error_rate": mean(labels),
                    "confidence_ap": average_precision(labels, [float(row["confidence_score"]) for row in part]),
                    "qwdc_ap": average_precision(labels, [float(row["qwdc_score"]) for row in part]),
                    "fused_ap": average_precision(labels, [float(row["fused_score"]) for row in part]),
                    "fused_ap_delta": average_precision(labels, [float(row["fused_score"]) for row in part])
                    - average_precision(labels, [float(row["confidence_score"]) for row in part]),
                    "confidence_p@5": _precision_at(labels, [float(row["confidence_score"]) for row in part], 0.05),
                    "fused_p@5": _precision_at(labels, [float(row["fused_score"]) for row in part], 0.05),
                }
            )
    return out


def _assign_confidence_bins(rows: list[dict[str, Any]], *, bins: int) -> list[dict[str, Any]]:
    ordered = sorted(range(len(rows)), key=lambda index: float(rows[index].get("confidence_margin", 0.0)))
    out = [dict(row) for row in rows]
    for rank, index in enumerate(ordered):
        out[index]["confidence_bin"] = min(bins - 1, int(math.floor(rank * bins / max(1, len(rows)))))
    return out


def _answer_prior_rows(rows: list[dict[str, Any]], *, groups: Sequence[str]) -> list[dict[str, Any]]:
    out = []
    for group in ["ALL", *groups]:
        subset = rows if group == "ALL" else [row for row in rows if str(row.get("group", "")) == str(group)]
        for pred in sorted({str(row.get("pred_answer", "")) for row in subset}):
            part = [row for row in subset if str(row.get("pred_answer", "")) == pred]
            if part:
                out.append(_answer_row(group, "pred_answer", pred, part))
        for target in sorted({str(row.get("target_answer", "")) for row in subset}):
            part = [row for row in subset if str(row.get("target_answer", "")) == target]
            if part:
                out.append(_answer_row(group, "target_answer", target, part))
    return out


def _answer_row(group: str, field: str, value: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [float(row["error"]) for row in rows]
    return {
        "group": group,
        "field": field,
        "value": value,
        "num_samples": len(rows),
        "error_rate": mean(labels),
        "confidence_ap": average_precision(labels, [float(row["confidence_score"]) for row in rows]),
        "fused_ap": average_precision(labels, [float(row["fused_score"]) for row in rows]),
        "fused_ap_delta": average_precision(labels, [float(row["fused_score"]) for row in rows])
        - average_precision(labels, [float(row["confidence_score"]) for row in rows]),
    }


def _layer_rows(rows: list[dict[str, Any]], *, groups: Sequence[str]) -> list[dict[str, Any]]:
    out = []
    for group in ["ALL", *groups]:
        subset = rows if group == "ALL" else [row for row in rows if str(row.get("group", "")) == str(group)]
        counts: dict[tuple[str, int], int] = {}
        for row in subset:
            error = int(float(row["error"]) > 0.5)
            key = (str(row.get("selected_config", "")), error)
            counts[key] = counts.get(key, 0) + 1
        total = len(subset)
        for (config, error), count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:20]:
            out.append(
                {
                    "group": group,
                    "selected_config": config,
                    "error": error,
                    "count": count,
                    "rate_within_group": count / total if total else 0.0,
                }
            )
    return out


def _case_rows(rows: list[dict[str, Any]], *, groups: Sequence[str], per_group: int = 12) -> list[dict[str, Any]]:
    out = []
    for group in groups:
        subset = [row for row in rows if str(row.get("group", "")) == str(group)]
        errors = [row for row in subset if float(row["error"]) > 0.5]
        correct = [row for row in subset if float(row["error"]) <= 0.5]
        for kind, part in (("top_error_risk", errors), ("top_correct_false_alarm", correct)):
            ordered = sorted(part, key=lambda row: float(row["fused_score"]), reverse=True)[:per_group]
            for rank, row in enumerate(ordered, start=1):
                out.append(
                    {
                        "group": group,
                        "case_type": kind,
                        "rank": rank,
                        "sample_id": row.get("sample_id", ""),
                        "error": row.get("error", 0.0),
                        "target_answer": row.get("target_answer", ""),
                        "pred_answer": row.get("pred_answer", ""),
                        "confidence_margin": row.get("confidence_margin", 0.0),
                        "confidence_score": row.get("confidence_score", 0.0),
                        "qwdc_score": row.get("qwdc_score", 0.0),
                        "fused_score": row.get("fused_score", 0.0),
                        "selected_config": row.get("selected_config", ""),
                        "question": row.get("question", ""),
                        "image": row.get("image", ""),
                    }
                )
    return out


def _precision_at(labels: list[float], scores: list[float], budget: float) -> float:
    if not labels:
        return 0.0
    count = max(1, min(len(labels), int(math.ceil(len(labels) * float(budget)))))
    selected = [label for _, label in sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)[:count]]
    return mean(selected)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _markdown(
    summary_rows: list[dict[str, Any]],
    prior_rows: list[dict[str, Any]],
    bin_rows: list[dict[str, Any]],
    answer_rows: list[dict[str, Any]],
    layer_rows: list[dict[str, Any]],
    case_rows: list[dict[str, Any]],
) -> str:
    return "\n".join(
        [
            "# QWDC Artifact Audit",
            "",
            "## Summary",
            "",
            _markdown_table(summary_rows, ["group", "num_samples", "error_rate", "confidence_ap", "qwdc_ap", "fused_ap", "fused_ap_delta", "fused_p@5_delta"]),
            "",
            "## Prior Baselines",
            "",
            _markdown_table(prior_rows[:12], ["kind", "name", "error_auroc", "error_average_precision", "precision_at_5pct"]),
            "",
            "## Confidence-Matched Wins",
            "",
            _markdown_table(_top_positive_bins(bin_rows), ["group", "confidence_bin", "num_samples", "error_rate", "confidence_ap", "fused_ap", "fused_ap_delta", "fused_p@5"]),
            "",
            "## Answer Prior Checks",
            "",
            _markdown_table(_top_abs_answer_rows(answer_rows), ["group", "field", "value", "num_samples", "error_rate", "confidence_ap", "fused_ap", "fused_ap_delta"]),
            "",
            "## Selected Layer Distribution",
            "",
            _markdown_table(layer_rows[:20], ["group", "selected_config", "error", "count", "rate_within_group"]),
            "",
            "## Case Study Seeds",
            "",
            _markdown_table(case_rows[:24], ["group", "case_type", "rank", "sample_id", "error", "target_answer", "pred_answer", "confidence_margin", "selected_config", "question"]),
            "",
            "## Reading",
            "",
            "- If a simple prior baseline approaches fused AP, the gain may be mostly benchmark artifact.",
            "- If fused stays above priors inside confidence-matched bins, the witness signal is doing work beyond confidence and answer priors.",
            "- Top-risk cases are seeds for qualitative visual inspection, not final evidence by themselves.",
            "",
        ]
    )


def _top_positive_bins(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    positive = [row for row in rows if float(row.get("fused_ap_delta", 0.0)) > 0.0 and float(row.get("error_rate", 0.0)) > 0.0]
    return sorted(positive or rows, key=lambda row: -float(row.get("fused_ap_delta", 0.0)))[:18]


def _top_abs_answer_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: abs(float(row.get("fused_ap_delta", 0.0))), reverse=True)[:18]


def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "_No rows._"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(_format(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def _format(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    text = str(value).replace("\n", " ").replace("|", "/")
    return text[:160]
