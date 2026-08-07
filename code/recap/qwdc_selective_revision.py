"""Witness-conditioned selective revision experiments.

The pipeline is deliberately split into offline planning, model scoring, and
offline evaluation.  Planning uses only deployable first-pass fields such as
confidence and witness-route risk.  Scoring can then reuse the existing direct
yes/no likelihood backends on a small selected subset.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from recap.io import read_json, read_jsonl, write_json, write_jsonl
from recap.metrics import mean
from recap.qwdc_budget_residual import _reconstruct_consistent
from recap.qwdc_witness_route import read_feature_rows


DEFAULT_REVIEW_BUDGETS = (0.01, 0.05, 0.1, 0.2, 0.3)


def build_revision_plan(
    probes: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    *,
    route_report: dict[str, Any] | None = None,
    risk_source: str = "strong_base",
    risk_field: str = "",
    budget: float = 0.1,
    max_samples: int | None = None,
    policy: str = "typed",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select high-risk samples and build second-pass yes/no probes."""

    aligned = _align_probe_features(probes, feature_rows)
    scores = _risk_scores([row for _, row in aligned], route_report=route_report, risk_source=risk_source, risk_field=risk_field)
    selected_indices = _top_indices(scores, budget=budget, max_samples=max_samples)
    selected: set[int] = set(selected_indices)
    selected_probes: list[dict[str, Any]] = []
    plan_rows: list[dict[str, Any]] = []
    labels = [float(row.get("error", 0.0)) for _, row in aligned]

    for rank, index in enumerate(selected_indices, start=1):
        probe, row = aligned[index]
        strategy = infer_revision_strategy(row, policy=policy)
        original_question = str(probe.get("question", row.get("question", "")))
        original_sample_id = str(probe.get("sample_id", row.get("sample_id", "")))
        revision_key = _row_key(row)
        revision_probe = dict(probe)
        revision_probe["sample_id"] = revision_key
        revision_probe["original_sample_id"] = original_sample_id
        revision_probe["revision_key"] = revision_key
        revision_probe["probe"] = f"revision_{policy}_{strategy}"
        revision_probe["question"] = revision_prompt(original_question, strategy=strategy)
        revision_probe["revision_policy"] = policy
        revision_probe["revision_strategy"] = strategy
        revision_probe["revision_rank"] = rank
        revision_probe["revision_budget"] = float(budget)
        revision_probe["revision_risk_source"] = risk_source
        revision_probe["revision_risk_score"] = float(scores[index])
        revision_probe["original_question"] = original_question
        revision_probe["original_pred_answer"] = str(row.get("pred_answer", ""))
        revision_probe["original_target_answer"] = str(row.get("target_answer", ""))
        revision_probe["original_correct"] = bool(row.get("correct", False))
        selected_probes.append(revision_probe)
        plan_rows.append(_plan_row(revision_probe, row=row, rank=rank))

    selected_labels = [labels[index] for index in selected_indices]
    report = {
        "num_samples": len(aligned),
        "num_selected": len(selected_indices),
        "selection_rate": len(selected_indices) / len(aligned) if aligned else 0.0,
        "budget": float(budget),
        "max_samples": int(max_samples) if max_samples is not None else None,
        "policy": policy,
        "risk_source": risk_source,
        "risk_field": risk_field,
        "base_accuracy": 1.0 - mean(labels),
        "selected_error_rate": mean(selected_labels),
        "selected_precision_as_error_detector": mean(selected_labels),
        "selected_error_recall": sum(selected_labels) / sum(labels) if sum(labels) else 0.0,
        "strategy_counts": _counts([row["revision_strategy"] for row in plan_rows]),
        "target_counts": _counts([row["target_answer"] for row in plan_rows]),
        "pred_counts": _counts([row["original_pred_answer"] for row in plan_rows]),
        "top_selected": plan_rows[:20],
        "selected_sample_ids": [str(aligned[index][1].get("sample_id", aligned[index][0].get("sample_id", ""))) for index in selected_indices],
        "selected_revision_keys": [_row_key(aligned[index][1]) for index in selected_indices],
        "unselected_sample_ids": [
            str(row.get("sample_id", probe.get("sample_id", ""))) for i, (probe, row) in enumerate(aligned) if i not in selected
        ],
    }
    return selected_probes, report


def run_revision_plan(
    *,
    probes_path: str | Path,
    features_path: str | Path,
    output_probes_path: str | Path,
    output_report_path: str | Path,
    route_report_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    route_report = read_json(route_report_path) if route_report_path else None
    revision_probes, report = build_revision_plan(
        read_jsonl(probes_path),
        read_feature_rows(features_path),
        route_report=route_report,
        **kwargs,
    )
    report["probes"] = str(probes_path)
    report["features"] = str(features_path)
    report["route_report"] = str(route_report_path or "")
    report["revision_probes"] = str(output_probes_path)
    write_jsonl(output_probes_path, revision_probes)
    write_json(output_report_path, report)
    return report


def evaluate_selective_revision(
    feature_rows: list[dict[str, Any]],
    revision_probes: list[dict[str, Any]],
    revision_scores: list[dict[str, Any]],
    *,
    accept_mode: str = "support",
    min_revision_support: float = 0.0,
    yes_to_no_support: float | None = None,
    no_to_yes_support: float | None = None,
    support_thresholds: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0),
    review_budgets: Sequence[float] = DEFAULT_REVIEW_BUDGETS,
) -> dict[str, Any]:
    """Merge first-pass predictions with selected second-pass predictions."""

    feature_by_key = {_row_key(row): row for row in feature_rows}
    probe_by_key = {_revision_key(row): row for row in revision_probes}
    score_by_key = {_revision_key(row): row for row in revision_scores}
    rows = [row for row in feature_rows if _row_key(row) in feature_by_key]
    selected_keys = {key for key in probe_by_key if key in score_by_key}

    eval_rows = []
    for row in rows:
        sample_id = str(row.get("sample_id", ""))
        key = _row_key(row)
        target = _answer(row.get("target_answer", ""))
        original_pred = _answer(row.get("pred_answer", ""))
        original_correct = original_pred == target
        strategy = ""
        revision_pred = ""
        revision_support = 0.0
        if key in selected_keys:
            score = score_by_key[key]
            probe = probe_by_key[key]
            strategy = str(probe.get("revision_strategy", score.get("revision_strategy", "")))
            revision_pred = _answer(score.get("pred_answer", ""))
            revision_support = _revision_support(score)
        eval_rows.append(
            {
                "sample_id": sample_id,
                "revision_key": key,
                "selected": key in selected_keys,
                "strategy": strategy,
                "revision_rank": int(probe_by_key.get(key, {}).get("revision_rank", 0)) if key in selected_keys else 0,
                "group": str(row.get("group", "")),
                "target_answer": target,
                "original_pred_answer": original_pred,
                "revision_pred_answer": revision_pred,
                "revision_support": revision_support,
                "original_correct": original_correct,
            }
        )

    report = _summary_from_eval_rows(
        eval_rows,
        accept_mode=accept_mode,
        min_revision_support=float(min_revision_support),
        yes_to_no_support=yes_to_no_support,
        no_to_yes_support=no_to_yes_support,
        review_budgets=review_budgets,
    )
    report["accept_mode"] = str(accept_mode)
    report["min_revision_support"] = float(min_revision_support)
    report["yes_to_no_support"] = None if yes_to_no_support is None else float(yes_to_no_support)
    report["no_to_yes_support"] = None if no_to_yes_support is None else float(no_to_yes_support)
    report["support_sweep"] = [
        _sweep_row(eval_rows, threshold=float(threshold), review_budgets=review_budgets) for threshold in support_thresholds
    ]
    report["directional_support_sweep"] = _directional_support_sweep(eval_rows, support_thresholds, review_budgets=review_budgets)
    return report


def run_revision_evaluation(
    *,
    features_path: str | Path,
    revision_probes_path: str | Path,
    revision_scores_path: str | Path,
    output_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    report = evaluate_selective_revision(
        read_feature_rows(features_path),
        read_jsonl(revision_probes_path),
        read_jsonl(revision_scores_path),
        **kwargs,
    )
    report["features"] = str(features_path)
    report["revision_probes"] = str(revision_probes_path)
    report["revision_scores"] = str(revision_scores_path)
    write_json(output_path, report)
    return report


def infer_revision_strategy(row: dict[str, Any], *, policy: str) -> str:
    normalized = str(policy).lower()
    if normalized == "generic":
        return "generic_recheck"
    if normalized == "typed":
        pred = _answer(row.get("pred_answer", ""))
        if pred == "yes":
            return "fabrication_verify"
        if pred == "no":
            return "omission_scan"
        return "witness_conflict"
    raise ValueError(f"Unknown revision policy: {policy}")


def revision_prompt(question: str, *, strategy: str) -> str:
    q = str(question).replace("<image>", "").strip()
    suffix = f"Question: {q}\nAnswer with exactly one word: yes or no."
    if strategy == "generic_recheck":
        return "Re-examine the image carefully and answer the question.\n" + suffix
    if strategy == "fabrication_verify":
        return (
            "The previous answer may have over-claimed the presence of something. "
            "Verify from the image only whether the object or condition asked about is actually visible.\n"
            + suffix
        )
    if strategy == "omission_scan":
        return (
            "The previous answer may have missed something visible. "
            "Scan the whole image for the object or condition asked about, including small or partially visible evidence.\n"
            + suffix
        )
    if strategy == "relation_recheck":
        return (
            "Focus on the exact visual relation or attribute in the question, not on object presence alone.\n"
            + suffix
        )
    return "Compare the visual evidence for yes and no, then choose the better supported answer.\n" + suffix


def _risk_scores(
    rows: list[dict[str, Any]],
    *,
    route_report: dict[str, Any] | None,
    risk_source: str,
    risk_field: str,
) -> list[float]:
    source = str(risk_source).lower()
    if source == "confidence":
        return [float(row.get("confidence_risk", 0.0)) for row in rows]
    if source == "strong_base":
        if route_report is None:
            raise ValueError("risk_source=strong_base requires --route-report")
        return [float(value) for value in _reconstruct_consistent(rows, route_report)["fused"]]
    if source == "feature_field":
        if not risk_field:
            raise ValueError("risk_source=feature_field requires --risk-field")
        return [float(row.get(risk_field, 0.0)) for row in rows]
    raise ValueError(f"Unknown risk source: {risk_source}")


def _align_probe_features(probes: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    probe_by_key = {_probe_key(probe): probe for probe in probes}
    probe_by_id = {str(probe.get("sample_id", "")): probe for probe in probes}
    aligned = []
    for row in rows:
        key = _row_key(row)
        sample_id = str(row.get("sample_id", ""))
        probe = probe_by_key.get(key) or probe_by_id.get(sample_id)
        if probe is None:
            continue
        aligned.append((probe, row))
    return aligned


def _row_key(row: dict[str, Any]) -> str:
    sample_id = str(row.get("sample_id", ""))
    group = str(row.get("group", "")).strip()
    return f"{group}::{sample_id}" if group else sample_id


def _probe_key(probe: dict[str, Any]) -> str:
    sample_id = str(probe.get("sample_id", ""))
    group = str(probe.get("group", probe.get("pope_split", probe.get("relation", probe.get("base_relation", ""))))).strip()
    return f"{group}::{sample_id}" if group else sample_id


def _revision_key(row: dict[str, Any]) -> str:
    return str(row.get("revision_key") or row.get("sample_id", ""))


def _top_indices(scores: list[float], *, budget: float, max_samples: int | None) -> list[int]:
    count = max(1, min(len(scores), int(math.ceil(len(scores) * float(budget))))) if scores else 0
    if max_samples is not None:
        count = min(count, int(max_samples))
    return [index for index, _ in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:count]]


def _plan_row(probe: dict[str, Any], *, row: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        "rank": int(rank),
        "sample_id": str(probe.get("sample_id", "")),
        "original_sample_id": str(probe.get("original_sample_id", probe.get("sample_id", ""))),
        "revision_key": str(probe.get("revision_key", "")),
        "revision_strategy": str(probe.get("revision_strategy", "")),
        "revision_risk_score": float(probe.get("revision_risk_score", 0.0)),
        "group": str(row.get("group", "")),
        "original_pred_answer": str(row.get("pred_answer", "")),
        "target_answer": str(row.get("target_answer", "")),
        "original_correct": bool(row.get("correct", False)),
        "question": str(probe.get("original_question", "")),
    }


def _answer(value: Any) -> str:
    text = str(value).strip().lower()
    if text.startswith("yes"):
        return "yes"
    if text.startswith("no"):
        return "no"
    return text


def _binary_f1(rows: list[dict[str, Any]], *, pred_key: str) -> dict[str, float]:
    tp = fp = fn = tn = 0
    for row in rows:
        pred_yes = _answer(row.get(pred_key, "")) == "yes"
        target_yes = _answer(row.get("target_answer", "")) == "yes"
        if pred_yes and target_yes:
            tp += 1
        elif pred_yes and not target_yes:
            fp += 1
        elif not pred_yes and target_yes:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _summary_from_eval_rows(
    rows: list[dict[str, Any]],
    *,
    accept_mode: str,
    min_revision_support: float,
    yes_to_no_support: float | None = None,
    no_to_yes_support: float | None = None,
    review_budgets: Sequence[float],
) -> dict[str, Any]:
    materialized = [
        _materialize_final(
            row,
            accept_mode=accept_mode,
            min_revision_support=min_revision_support,
            yes_to_no_support=yes_to_no_support,
            no_to_yes_support=no_to_yes_support,
        )
        for row in rows
    ]
    before = [1.0 if row["original_correct"] else 0.0 for row in materialized]
    after = [1.0 if row["final_correct"] else 0.0 for row in materialized]
    selected_rows = [row for row in materialized if row["selected"]]
    accepted_rows = [row for row in selected_rows if row["accepted_revision"]]
    original_errors = [row for row in selected_rows if not row["original_correct"]]
    original_corrects = [row for row in selected_rows if row["original_correct"]]
    recoveries = [row for row in selected_rows if not row["original_correct"] and row["final_correct"]]
    harms = [row for row in selected_rows if row["original_correct"] and not row["final_correct"]]
    return {
        "num_samples": len(materialized),
        "num_selected": len(selected_rows),
        "num_accepted": len(accepted_rows),
        "selection_rate": len(selected_rows) / len(materialized) if materialized else 0.0,
        "accept_rate": len(accepted_rows) / len(selected_rows) if selected_rows else 0.0,
        "base_accuracy": mean(before),
        "selective_accuracy": mean(after),
        "accuracy_delta": mean(after) - mean(before),
        "base_yes_f1": _binary_f1(materialized, pred_key="original_pred_answer"),
        "selective_yes_f1": _binary_f1(materialized, pred_key="final_pred_answer"),
        "selected_original_accuracy": mean([1.0 if row["original_correct"] else 0.0 for row in selected_rows]),
        "selected_revision_accuracy": mean([1.0 if row["final_correct"] else 0.0 for row in selected_rows]),
        "accepted_revision_accuracy": mean([1.0 if row["final_correct"] else 0.0 for row in accepted_rows]),
        "selected_error_rate": mean([0.0 if row["original_correct"] else 1.0 for row in selected_rows]),
        "changed_answer_rate": mean([1.0 if row["changed"] else 0.0 for row in selected_rows]),
        "recoveries": len(recoveries),
        "harms": len(harms),
        "net_fixes": len(recoveries) - len(harms),
        "recovery_rate": len(recoveries) / len(original_errors) if original_errors else 0.0,
        "harm_rate": len(harms) / len(original_corrects) if original_corrects else 0.0,
        "compute_rate": len(selected_rows) / len(materialized) if materialized else 0.0,
        "review_budgets": [float(value) for value in review_budgets],
        "by_strategy": _breakdown(selected_rows, "strategy"),
        "by_group": _breakdown(selected_rows, "group"),
        "by_target": _breakdown(selected_rows, "target_answer"),
        "top_budget_simulation": _budget_simulation(materialized, review_budgets=review_budgets),
    }


def _sweep_row(rows: list[dict[str, Any]], *, threshold: float, review_budgets: Sequence[float]) -> dict[str, Any]:
    summary = _summary_from_eval_rows(rows, accept_mode="support", min_revision_support=threshold, review_budgets=review_budgets)
    return {
        "min_revision_support": float(threshold),
        "num_accepted": summary["num_accepted"],
        "accept_rate": summary["accept_rate"],
        "selective_accuracy": summary["selective_accuracy"],
        "accuracy_delta": summary["accuracy_delta"],
        "recoveries": summary["recoveries"],
        "harms": summary["harms"],
        "net_fixes": summary["net_fixes"],
        "changed_answer_rate": summary["changed_answer_rate"],
    }


def _directional_support_sweep(
    rows: list[dict[str, Any]],
    thresholds: Sequence[float],
    *,
    review_budgets: Sequence[float],
) -> list[dict[str, Any]]:
    out = []
    for yes_to_no in thresholds:
        for no_to_yes in thresholds:
            summary = _summary_from_eval_rows(
                rows,
                accept_mode="directional",
                min_revision_support=0.0,
                yes_to_no_support=float(yes_to_no),
                no_to_yes_support=float(no_to_yes),
                review_budgets=review_budgets,
            )
            out.append(
                {
                    "yes_to_no_support": float(yes_to_no),
                    "no_to_yes_support": float(no_to_yes),
                    "num_accepted": summary["num_accepted"],
                    "accept_rate": summary["accept_rate"],
                    "selective_accuracy": summary["selective_accuracy"],
                    "accuracy_delta": summary["accuracy_delta"],
                    "recoveries": summary["recoveries"],
                    "harms": summary["harms"],
                    "net_fixes": summary["net_fixes"],
                    "changed_answer_rate": summary["changed_answer_rate"],
                }
            )
    return sorted(out, key=lambda row: (row["net_fixes"], row["recoveries"], -row["harms"]), reverse=True)


def _materialize_final(
    row: dict[str, Any],
    *,
    accept_mode: str,
    min_revision_support: float,
    yes_to_no_support: float | None = None,
    no_to_yes_support: float | None = None,
) -> dict[str, Any]:
    out = dict(row)
    accepted = _accept_revision(
        row,
        accept_mode=accept_mode,
        min_revision_support=min_revision_support,
        yes_to_no_support=yes_to_no_support,
        no_to_yes_support=no_to_yes_support,
    )
    final_pred = _answer(row.get("revision_pred_answer", "")) if accepted else _answer(row.get("original_pred_answer", ""))
    target = _answer(row.get("target_answer", ""))
    out["accepted_revision"] = accepted
    out["final_pred_answer"] = final_pred
    out["final_correct"] = final_pred == target
    out["changed"] = final_pred != _answer(row.get("original_pred_answer", ""))
    out["revised_correct"] = (_answer(row.get("revision_pred_answer", "")) == target) if row.get("selected") else None
    return out


def _accept_revision(
    row: dict[str, Any],
    *,
    accept_mode: str,
    min_revision_support: float,
    yes_to_no_support: float | None = None,
    no_to_yes_support: float | None = None,
) -> bool:
    if not bool(row.get("selected")):
        return False
    support = float(row.get("revision_support", 0.0))
    mode = str(accept_mode)
    if mode == "support":
        return support >= float(min_revision_support)
    if mode == "directional":
        original = _answer(row.get("original_pred_answer", ""))
        revision = _answer(row.get("revision_pred_answer", ""))
        if original == revision:
            return False
        if original == "yes" and revision == "no":
            threshold = float(min_revision_support if yes_to_no_support is None else yes_to_no_support)
            return support >= threshold
        if original == "no" and revision == "yes":
            threshold = float(min_revision_support if no_to_yes_support is None else no_to_yes_support)
            return support >= threshold
        return False
    raise ValueError(f"Unknown revision accept_mode: {accept_mode}")


def _revision_support(score: dict[str, Any]) -> float:
    if "support_pred" in score:
        return float(score.get("support_pred", 0.0))
    if "margin" in score:
        return abs(float(score.get("margin", 0.0)))
    return 0.0


def _breakdown(rows: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get(field, "")), []).append(row)
    out = []
    for key, group_rows in sorted(groups.items()):
        original = [1.0 if row["original_correct"] else 0.0 for row in group_rows]
        final = [1.0 if row["final_correct"] else 0.0 for row in group_rows]
        recoveries = sum(1 for row in group_rows if not row["original_correct"] and row["final_correct"])
        harms = sum(1 for row in group_rows if row["original_correct"] and not row["final_correct"])
        out.append(
            {
                "value": key,
                "num_selected": len(group_rows),
                "original_accuracy": mean(original),
                "revision_accuracy": mean(final),
                "accuracy_delta": mean(final) - mean(original),
                "recoveries": recoveries,
                "harms": harms,
                "net_fixes": recoveries - harms,
            }
        )
    return out


def _budget_simulation(rows: list[dict[str, Any]], *, review_budgets: Sequence[float]) -> list[dict[str, Any]]:
    selected_rows = sorted([row for row in rows if row["selected"]], key=lambda row: int(row.get("revision_rank", 0)))
    total = len(rows)
    out = []
    for budget in review_budgets:
        count = min(len(selected_rows), max(1, int(math.ceil(total * float(budget)))) if total else 0)
        subset = selected_rows[:count]
        recoveries = sum(1 for row in subset if not row["original_correct"] and row["final_correct"])
        harms = sum(1 for row in subset if row["original_correct"] and not row["final_correct"])
        out.append(
            {
                "budget": float(budget),
                "num_revised": count,
                "recoveries": recoveries,
                "harms": harms,
                "net_fixes": recoveries - harms,
                "accuracy_delta": (recoveries - harms) / total if total else 0.0,
            }
        )
    return out


def _counts(values: Sequence[str]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda item: (-counts[item], item))]
