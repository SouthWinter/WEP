"""Qualitative case-study extraction for QWDC risk portfolios."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from recap.qwdc_evidence_ensemble_portfolio import _ensemble_scores
from recap.qwdc_global_fused_portfolio import _combine_standardized, _risk_for_config, _score_rows, _split_fold, stability_gated_portfolio_analysis
from recap.qwdc_witness_route import read_feature_rows


def build_case_studies(
    *,
    feature_reports: Sequence[tuple[str, str | Path]],
    metadata_paths: Sequence[str | Path],
    output_path: str | Path,
    portfolio_reports: Sequence[tuple[str, str | Path]] | None = None,
    seed: int = 0,
    top_budget: float = 0.10,
    confidence_safe_threshold: float = 0.50,
    cases_per_report: int = 5,
) -> dict[str, Any]:
    metadata = _read_metadata(metadata_paths)
    portfolios = {name: json.loads(Path(path).read_text(encoding="utf-8")) for name, path in (portfolio_reports or [])}
    groups = []
    for name, features_path in feature_reports:
        rows = read_feature_rows(features_path)
        if name in portfolios:
            report, score_rows = _score_with_fixed_portfolio(rows, portfolios[name], seed=seed)
        else:
            report = stability_gated_portfolio_analysis(rows, include_scores=True, seed=seed)
            score_rows = report.pop("score_rows", [])
        cases = _select_cases(
            name=name,
            score_rows=score_rows,
            features=rows,
            metadata=metadata,
            top_budget=top_budget,
            confidence_safe_threshold=confidence_safe_threshold,
            limit=cases_per_report,
        )
        groups.append(
            {
                "name": name,
                "features": str(features_path),
                "num_samples": report.get("num_samples", 0),
                "error_rate": report.get("error_rate", 0.0),
                "selected_portfolio": report.get("stability_gate", {}).get("selected_portfolio", report.get("portfolio", "")),
                "cases": cases,
            }
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_markdown(groups), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps({"groups": groups}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": str(output), "json": str(json_path), "groups": groups}


def _score_with_fixed_portfolio(rows: list[dict[str, Any]], portfolio: dict[str, Any], *, seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if portfolio.get("portfolio") == "topk_evidence_ensemble":
        return _score_with_fixed_ensemble_portfolio(rows, portfolio, seed=seed)

    usable = [row for row in rows if row.get("layer_risks")]
    labels = [float(row["error"]) for row in usable]
    confidence = [float(row["confidence_risk"]) for row in usable]
    qwdc = [0.0] * len(usable)
    fused = [0.0] * len(usable)
    fold_count = int(portfolio.get("fold_count", 5))
    route_by_fold = {int(row.get("fold", index)): row for index, row in enumerate(portfolio.get("folds", []))}
    for fold in range(fold_count):
        route = route_by_fold.get(fold)
        if route is None:
            continue
        config = str(route["selected_config"])
        beta = float(route["selected_beta"])
        train_indices, test_indices = _split_fold(usable, fold=fold, seed=seed, folds=fold_count)
        train_conf = [confidence[index] for index in train_indices]
        train_qwdc = [_risk_for_config(usable[index], config) for index in train_indices]
        test_conf = [confidence[index] for index in test_indices]
        test_qwdc = [_risk_for_config(usable[index], config) for index in test_indices]
        test_fused = _combine_standardized(train_conf, train_qwdc, test_conf, test_qwdc, beta)
        for index, q_score, f_score in zip(test_indices, test_qwdc, test_fused):
            qwdc[index] = float(q_score)
            fused[index] = float(f_score)
    report = {
        "num_samples": len(usable),
        "error_rate": sum(labels) / len(labels) if labels else 0.0,
        "portfolio": portfolio.get("portfolio", ""),
        "stability_gate": portfolio.get("stability_gate", {}),
    }
    return report, _score_rows(usable, labels, confidence, qwdc, fused)


def _score_with_fixed_ensemble_portfolio(rows: list[dict[str, Any]], portfolio: dict[str, Any], *, seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    usable = [row for row in rows if row.get("layer_risks")]
    labels = [float(row["error"]) for row in usable]
    confidence = [float(row["confidence_risk"]) for row in usable]
    evidence = [0.0] * len(usable)
    fused = [0.0] * len(usable)
    fold_count = int(portfolio.get("fold_count", 5))
    route_by_fold = {int(row.get("fold", index)): row for index, row in enumerate(portfolio.get("folds", []))}
    for fold in range(fold_count):
        route = route_by_fold.get(fold)
        if route is None:
            continue
        configs = [str(item) for item in route.get("selected_configs", [])]
        beta = float(route.get("selected_beta", 0.0))
        train_indices, test_indices = _split_fold(usable, fold=fold, seed=seed, folds=fold_count)
        train_ensemble = _ensemble_scores(usable, train_indices, train_indices, configs)
        test_ensemble = _ensemble_scores(usable, train_indices, test_indices, configs)
        test_fused = _combine_standardized(
            [confidence[index] for index in train_indices],
            train_ensemble,
            [confidence[index] for index in test_indices],
            test_ensemble,
            beta,
        )
        for index, evidence_score, fused_score in zip(test_indices, test_ensemble, test_fused):
            evidence[index] = float(evidence_score)
            fused[index] = float(fused_score)
    report = {
        "num_samples": len(usable),
        "error_rate": sum(labels) / len(labels) if labels else 0.0,
        "portfolio": portfolio.get("portfolio", ""),
    }
    score_rows = [
        {
            "sample_id": str(row.get("sample_id", index)),
            "error": float(labels[index]),
            "confidence": float(confidence[index]),
            "qwdc": float(evidence[index]),
            "evidence_ensemble": float(evidence[index]),
            "fused": float(fused[index]),
        }
        for index, row in enumerate(usable)
    ]
    return report, score_rows


def _select_cases(
    *,
    name: str,
    score_rows: list[dict[str, Any]],
    features: list[dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
    top_budget: float,
    confidence_safe_threshold: float,
    limit: int,
) -> list[dict[str, Any]]:
    feature_by_id = {str(row.get("sample_id", "")): row for row in features}
    confidence_rank = _rank_fraction(score_rows, "confidence")
    fused_rank = _rank_fraction(score_rows, "fused")
    scored = []
    for row in score_rows:
        sample_id = str(row.get("sample_id", ""))
        error = float(row.get("error", 0.0)) > 0.5
        conf_frac = confidence_rank.get(sample_id, 1.0)
        fused_frac = fused_rank.get(sample_id, 1.0)
        if not error or fused_frac > float(top_budget) or conf_frac < float(confidence_safe_threshold):
            continue
        feature = feature_by_id.get(sample_id, {})
        meta = metadata.get(sample_id, {})
        improvement = conf_frac - fused_frac
        scored.append(
            {
                "dataset_run": name,
                "sample_id": sample_id,
                "rank_shift": improvement,
                "confidence_rank_pct": conf_frac,
                "method_rank_pct": fused_frac,
                "confidence_risk": float(row.get("confidence", 0.0)),
                "method_risk": float(row.get("fused", 0.0)),
                "qwdc_risk": float(row.get("qwdc", row.get("evidence_ensemble", 0.0))),
                "confidence_margin": float(feature.get("confidence_margin", 0.0)),
                "pred_answer": str(feature.get("pred_answer", meta.get("pred_answer", ""))),
                "target_answer": str(feature.get("target_answer", meta.get("target_answer", ""))),
                "question": str(meta.get("question", "")),
                "image": str(meta.get("image", "")),
                "image_path": _absolute_image_path(meta.get("image", "")),
                "relation": str(meta.get("relation", meta.get("base_relation", feature.get("group", "")))),
                "group": str(feature.get("group", meta.get("amber_category", ""))),
                "source_dataset": str(meta.get("source_dataset", meta.get("dataset", ""))),
                "top_evidence_routes": _top_layer_risks(feature.get("layer_risks", {}), limit=5),
            }
        )
    scored.sort(key=lambda row: (row["rank_shift"], -row["method_rank_pct"]), reverse=True)
    return scored[: int(limit)]


def _rank_fraction(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    ordered = sorted(rows, key=lambda row: float(row.get(key, 0.0)), reverse=True)
    total = max(1, len(ordered))
    return {str(row.get("sample_id", "")): (index + 1) / total for index, row in enumerate(ordered)}


def _read_metadata(paths: Sequence[str | Path]) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                sample_id = str(row.get("sample_id", ""))
                if not sample_id or sample_id in metadata:
                    continue
                metadata[sample_id] = row
    return metadata


def _top_layer_risks(layer_risks: Any, *, limit: int) -> list[dict[str, Any]]:
    if not isinstance(layer_risks, dict):
        return []
    rows = [{"route": str(key), "risk": float(value)} for key, value in layer_risks.items()]
    rows.sort(key=lambda row: row["risk"], reverse=True)
    return rows[:limit]


def _absolute_image_path(image: Any) -> str:
    text = str(image or "")
    if not text:
        return ""
    path = Path(text)
    if path.is_absolute():
        return str(path)
    return str((Path.cwd() / path).resolve())


def _markdown(groups: list[dict[str, Any]]) -> str:
    lines = ["# QWDC Qualitative Case Studies", ""]
    lines.append(
        "Selected cases are real errors that confidence ranks as relatively safe, "
        "while the witness evidence portfolio ranks them inside the top-risk budget."
    )
    lines.append("")
    for group in groups:
        lines.append(f"## {group['name']}")
        lines.append("")
        lines.append(
            f"- Samples: {int(group['num_samples'])}; error rate: {float(group['error_rate']):.4f}; "
            f"portfolio: `{group['selected_portfolio']}`"
        )
        if not group["cases"]:
            lines.append("- No cases matched the current thresholds.")
            lines.append("")
            continue
        for index, case in enumerate(group["cases"], start=1):
            lines.append("")
            lines.append(f"### {index}. {case['sample_id']}")
            lines.append("")
            if case["image_path"]:
                lines.append(f"![{case['sample_id']}]({case['image_path']})")
                lines.append("")
            lines.append(f"- Question: {case['question']}")
            lines.append(f"- Prediction / target: `{case['pred_answer']}` / `{case['target_answer']}`")
            lines.append(f"- Relation/group: `{case['relation']}` / `{case['group']}`")
            lines.append(
                f"- Rank shift: confidence {case['confidence_rank_pct']:.1%} -> method {case['method_rank_pct']:.1%} "
                f"(shift {case['rank_shift']:.1%})"
            )
            lines.append(
                f"- Risks: confidence={case['confidence_risk']:.4f}, qwdc={case['qwdc_risk']:.4f}, "
                f"method={case['method_risk']:.4f}; confidence margin={case['confidence_margin']:.4f}"
            )
            if case["top_evidence_routes"]:
                routes = ", ".join(f"{row['route']}:{row['risk']:.4f}" for row in case["top_evidence_routes"])
                lines.append(f"- Top witness routes: {routes}")
        lines.append("")
    return "\n".join(lines)
