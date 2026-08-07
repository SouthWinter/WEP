"""Formula-level ablations from stored WEP token maps.

This module recomputes route features from stored per-layer visual evidence and
evaluates each formula variant with the same held-out portfolio/fusion protocol
used by the main route experiments. It intentionally refuses to approximate
variants that require tensors not stored in the token-map records.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from recap.metrics import average_precision, mean, roc_auc
from recap.qwdc_evidence_ensemble_portfolio import evidence_ensemble_portfolio_analysis
from recap.qwdc_evidence_ensemble_portfolio import _ensemble_scores, _select_ensemble_fit
from recap.qwdc_fusion import default_betas
from recap.qwdc_witness_route import _combine_standardized, _fold_bucket, _full_risk_metrics


FORMULA_RUNS: tuple[tuple[str, str], ...] = (
    ("VSR", "runs/qwdc_all_layer_scores_full/qwdc_scores.jsonl"),
    ("AMBER-100", "runs/qwdc_faithfulness_amber_qwen_100/qwdc_scores_token_maps.jsonl"),
    ("Causal-100", "runs/qwdc_faithfulness_causal_qwen_100/qwdc_scores_token_maps.jsonl"),
    ("Hallusion-100", "runs/qwdc_faithfulness_hallusion_qwen_100/qwdc_scores_token_maps.jsonl"),
)

VARIANT_ORDER = [
    "confidence",
    "all_visual",
    "unsigned",
    "no_transport",
    "no_subject_object",
    "with_layer_gate",
    "uniform_layers",
    "full_wep",
]

VARIANT_LABELS = {
    "confidence": "Confidence only",
    "all_visual": "Conf. + all visual evidence",
    "unsigned": "Conf. + unsigned evidence",
    "no_transport": "Conf. + signed evidence, no text-to-visual transport",
    "no_subject_object": "No subject/object split",
    "with_layer_gate": "With per-layer margin gate",
    "uniform_layers": "Uniform all-layer average",
    "full_wep": "Full WEP",
}

VARIANT_QUESTIONS = {
    "confidence": "Baseline",
    "all_visual": "Is question-bound witnessing necessary?",
    "unsigned": "Is evidence sign necessary?",
    "no_transport": "Is text-to-visual transport necessary?",
    "no_subject_object": "Is the dual-entity overlap necessary?",
    "with_layer_gate": "Does a per-layer margin gate help?",
    "uniform_layers": "Is validation portfolio selection necessary?",
    "full_wep": "Final formula-level route portfolio",
}


def run_formula_ablation(
    *,
    runs: Sequence[tuple[str, str | Path]] | None = FORMULA_RUNS,
    output_dir: str | Path = "runs/qwdc_formula_ablation",
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset_reports = []
    runs = FORMULA_RUNS if runs is None else runs
    for name, path in runs:
        rows = list(_read_records(Path(path)))
        report = _run_one_dataset(
            name=name,
            records=rows,
            folds=folds,
            seed=seed,
            selection_metric=selection_metric,
        )
        dataset_path = out / f"{_slug(name)}.json"
        dataset_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        dataset_reports.append({**report, "report": str(dataset_path)})

    summary = _summary(dataset_reports)
    (out / "formula_ablation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "formula_ablation_summary.md").write_text(_markdown_table(summary), encoding="utf-8")
    tex = _latex_table(summary)
    tex_path = out / "table_formula_ablation.tex"
    tex_path.write_text(tex, encoding="utf-8")
    return {"output_dir": str(out), "summary": summary, "tex": str(tex_path)}


def extract_formula_feature_rows(
    *,
    scores_path: str | Path,
    output_path: str | Path,
    variant: str = "full_wep",
) -> dict[str, Any]:
    """Stream one compact formula-family variant into portfolio features."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    configs: set[str] = set()
    with Path(scores_path).open("r", encoding="utf-8") as source, output.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            compact = record.get("qwdc_formula_family_layer_risks")
            if not isinstance(compact, dict):
                continue
            row = _feature_row(record, variant=variant)
            configs.update(row["layer_risks"])
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    if count == 0:
        raise ValueError(f"No {variant!r} formula-family records found in {scores_path}")
    return {
        "scores": str(scores_path),
        "output": str(output_path),
        "variant": variant,
        "num_samples": count,
        "num_configs": len(configs),
        "configs": sorted(configs),
    }


def _read_records(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if (
                    row.get("qwdc_per_layer_normalized_visual_evidence")
                    and row.get("qwdc_layer_gates")
                ) or row.get("qwdc_formula_family_layer_risks"):
                    yield row


def _run_one_dataset(
    *,
    name: str,
    records: list[dict[str, Any]],
    folds: int,
    seed: int,
    selection_metric: str,
) -> dict[str, Any]:
    if not records:
        raise ValueError(f"No usable token-map records for {name}")
    base_rows = [_base_row(record) for record in records]
    labels = [float(row["error"]) for row in base_rows]
    confidence = [float(row["confidence_risk"]) for row in base_rows]
    confidence_report = {
        "variant": "confidence",
        "status": "ok",
        "method": "confidence",
        **_full_risk_metrics(labels, confidence, review_budgets=(0.01, 0.05, 0.1, 0.2, 0.3)),
    }

    variants: dict[str, dict[str, Any]] = {"confidence": confidence_report}
    compact_no_transport = all(
        any(
            str(key).startswith("no_transport:")
            for key in (record.get("qwdc_formula_family_layer_risks") or {})
        )
        for record in records
    )
    selected_variants = ["all_visual", "unsigned", "no_subject_object", "with_layer_gate", "full_wep"]
    if compact_no_transport:
        selected_variants.insert(2, "no_transport")
    for variant in selected_variants:
        feature_rows = [_feature_row(record, variant=variant) for record in records]
        report = evidence_ensemble_portfolio_analysis(
            feature_rows,
            top_k_rule="select",
            folds=folds,
            seed=seed,
            selection_metric=selection_metric,
            include_scores=False,
        )
        fused = _method(report, "ensemble_fused")
        variants[variant] = {
            "variant": variant,
            "status": "ok",
            "method": "selected_portfolio",
            "num_configs": report.get("num_configs", 0),
            "top_k_counts": report.get("top_k_counts", []),
            "beta_counts": report.get("beta_counts", []),
            **fused,
        }

    full_rows = [_feature_row(record, variant="full_wep") for record in records]
    variants["uniform_layers"] = {
        "variant": "uniform_layers",
        "status": "ok",
        "method": "fixed_uniform_all_routes",
        **_uniform_all_routes(full_rows, folds=folds, seed=seed, selection_metric=selection_metric),
    }
    if not compact_no_transport:
        variants["no_transport"] = {
            "variant": "no_transport",
            "status": "unavailable",
            "reason": "Stored records contain post-transport E_{l,y}(v), but not pre-transport source-token contributions C_{l,y}(s).",
        }

    conf_ap = confidence_report["error_average_precision"]
    conf_auroc = confidence_report["error_auroc"]
    for row in variants.values():
        if row.get("status") == "ok":
            row["delta_ap"] = float(row["error_average_precision"] - conf_ap)
            row["delta_auroc"] = float(row["error_auroc"] - conf_auroc)
    return {
        "name": name,
        "num_samples": len(base_rows),
        "error_rate": mean(labels),
        "folds": int(folds),
        "seed": int(seed),
        "selection_metric": selection_metric,
        "variants": [variants[key] for key in VARIANT_ORDER],
    }


def _base_row(record: dict[str, Any]) -> dict[str, Any]:
    logits = [float(value) for value in record.get("candidate_logits", [])]
    if len(logits) < 2:
        raise ValueError("Formula ablation requires at least two candidate logits")
    pred_index = max(range(len(logits)), key=logits.__getitem__)
    ordered = sorted(logits, reverse=True)
    labels = [str(value) for value in record.get("candidate_labels", [])]
    target = str(record.get("target_answer", "")).lower()
    correct = bool(record.get("correct", labels and labels[pred_index].lower() == target))
    return {
        "sample_id": str(record.get("sample_id", "")),
        "group": str(record.get("relation", record.get("base_relation", ""))),
        "correct": correct,
        "error": 0.0 if correct else 1.0,
        "confidence_risk": -(ordered[0] - ordered[1]),
        "confidence_margin": ordered[0] - ordered[1],
        "pred_answer": labels[pred_index] if labels else "",
        "target_answer": target,
    }


def _feature_row(record: dict[str, Any], *, variant: str) -> dict[str, Any]:
    if variant in {
        "reference_contrast",
        "dual_reference",
        "witness_and_contrast",
        "global_and_contrast",
        "reference_centered",
        "evidence_basis",
    }:
        witness = _feature_row(record, variant="full_wep")
        global_visual = _feature_row(record, variant="all_visual")
        witness_risks = witness["layer_risks"]
        global_risks = global_visual["layer_risks"]
        contrast_risks = {
            name: float(value) - float(global_risks.get(name, 0.0))
            for name, value in witness_risks.items()
        }
        if variant == "reference_contrast":
            witness["layer_risks"] = contrast_risks
        elif variant == "dual_reference":
            witness["layer_risks"] = {
                **{f"witness_{name}": float(value) for name, value in witness_risks.items()},
                **{f"global_{name}": float(value) for name, value in global_risks.items()},
            }
        elif variant == "witness_and_contrast":
            witness["layer_risks"] = {
                **{f"witness_{name}": float(value) for name, value in witness_risks.items()},
                **{f"contrast_{name}": float(value) for name, value in contrast_risks.items()},
            }
        elif variant in {"global_and_contrast", "reference_centered"}:
            residual_prefix = "residual" if variant == "reference_centered" else "contrast"
            witness["layer_risks"] = {
                **{f"global_{name}": float(value) for name, value in global_risks.items()},
                **{f"{residual_prefix}_{name}": float(value) for name, value in contrast_risks.items()},
            }
        else:
            witness["layer_risks"] = {
                **{f"global_{name}": float(value) for name, value in global_risks.items()},
                **{f"witness_{name}": float(value) for name, value in witness_risks.items()},
                **{f"contrast_{name}": float(value) for name, value in contrast_risks.items()},
            }
        return witness

    row = _base_row(record)
    compact = record.get("qwdc_formula_family_layer_risks")
    if isinstance(compact, dict):
        compact_variant = variant
        if (
            variant == "full_wep"
            and not any(str(key).startswith("with_layer_gate:") for key in compact)
            and any(str(key).startswith("no_gate:") for key in compact)
        ):
            compact_variant = "no_gate"
        elif variant == "with_layer_gate" and not any(
            str(key).startswith("with_layer_gate:") for key in compact
        ):
            compact_variant = "full_wep"
        prefix = f"{compact_variant}:"
        risks = {
            str(key).split(":", 1)[1]: float(value)
            for key, value in compact.items()
            if str(key).startswith(prefix)
        }
        if (
            variant in {"all_visual", "unsigned", "no_subject_object"}
            and not any(str(key).startswith("with_layer_gate:") for key in compact)
        ):
            risks = _remove_legacy_layer_gate(record, risks)
        if not risks:
            raise ValueError(f"Compact formula-family record has no {variant!r} routes")
        row["layer_risks"] = risks
        return row

    logits = [float(value) for value in record.get("candidate_logits", [])]
    pred_index = max(range(len(logits)), key=logits.__getitem__)
    per_layer = np.asarray(record["qwdc_per_layer_normalized_visual_evidence"], dtype=np.float32)
    gates = np.asarray(record["qwdc_layer_gates"], dtype=np.float32)
    layer_indices = [int(value) for value in record.get("qwdc_layer_indices", list(range(per_layer.shape[0])))]
    coverage = float((record.get("qwdc_coverage") or [1.0] * len(logits))[pred_index])
    subject = _normalize_positive(record["qwdc_subject_witness"])
    obj = _normalize_positive(record["qwdc_object_witness"])
    n_visual = len(subject)
    uniform = np.full(n_visual, 1.0 / max(1, n_visual), dtype=np.float32)
    union = _normalize_positive(np.maximum(subject, obj))

    layer_risks: dict[str, float] = {}
    for position, layer in enumerate(layer_indices):
        evidence = np.asarray(per_layer[position, pred_index, :], dtype=np.float32)
        gate = float(gates[pred_index, position]) if gates.ndim == 2 and variant != "full_wep" else 1.0
        scale = coverage * gate
        if variant == "all_visual":
            _add_signed_routes(layer_risks, layer, evidence, uniform, uniform, scale=scale)
        elif variant == "unsigned":
            abs_dist = _normalize_positive(np.abs(evidence))
            support = min(float(np.minimum(abs_dist, subject).sum()), float(np.minimum(abs_dist, obj).sum()))
            layer_risks[f"layer{layer}_unsigned"] = -scale * support
        elif variant == "no_subject_object":
            _add_union_routes(layer_risks, layer, evidence, union, scale=scale)
        elif variant in {"with_layer_gate", "full_wep"}:
            _add_signed_routes(layer_risks, layer, evidence, subject, obj, scale=scale)
        else:
            raise ValueError(f"Unknown formula variant: {variant}")

    row["layer_risks"] = layer_risks
    return row


def _remove_legacy_layer_gate(record: dict[str, Any], risks: dict[str, float]) -> dict[str, float]:
    """Undo the gate used by early compact formula-family records.

    Those records store ``coverage * gate * overlap`` together with the exact
    per-layer gate, so the corresponding one-factor ablations can be recovered
    without materializing token maps again.
    """

    logits = [float(value) for value in record.get("candidate_logits", [])]
    if not logits:
        return risks
    pred_index = max(range(len(logits)), key=logits.__getitem__)
    gates = record.get("qwdc_layer_gates") or []
    layers = [int(value) for value in record.get("qwdc_layer_indices", [])]
    if pred_index >= len(gates) or not layers:
        return risks
    gate_by_layer = {
        layer: float(gate)
        for layer, gate in zip(layers, gates[pred_index])
    }
    restored = {}
    for name, value in risks.items():
        head = str(name).split("_", 1)[0]
        if not head.startswith("layer"):
            restored[name] = float(value)
            continue
        try:
            layer = int(head[len("layer") :])
        except ValueError:
            restored[name] = float(value)
            continue
        gate = gate_by_layer.get(layer, 1.0)
        restored[name] = float(value) / gate if abs(gate) > 1e-12 else 0.0
    return restored


def _add_signed_routes(layer_risks: dict[str, float], layer: int, evidence: np.ndarray, subject: np.ndarray, obj: np.ndarray, *, scale: float) -> None:
    positive = _normalize_positive(np.maximum(evidence, 0.0))
    negative = _normalize_positive(np.maximum(-evidence, 0.0))
    support = min(float(np.minimum(positive, subject).sum()), float(np.minimum(positive, obj).sum()))
    contradiction = max(float(np.minimum(negative, subject).sum()), float(np.minimum(negative, obj).sum()))
    layer_risks[f"layer{layer}_positive"] = -float(scale) * support
    layer_risks[f"layer{layer}_negative"] = float(scale) * contradiction


def _add_union_routes(layer_risks: dict[str, float], layer: int, evidence: np.ndarray, union: np.ndarray, *, scale: float) -> None:
    positive = _normalize_positive(np.maximum(evidence, 0.0))
    negative = _normalize_positive(np.maximum(-evidence, 0.0))
    support = float(np.minimum(positive, union).sum())
    contradiction = float(np.minimum(negative, union).sum())
    layer_risks[f"layer{layer}_positive"] = -float(scale) * support
    layer_risks[f"layer{layer}_negative"] = float(scale) * contradiction


def _normalize_positive(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    arr = np.maximum(arr, 0.0)
    total = float(arr.sum())
    if total <= 1e-8:
        return np.full(arr.shape, 1.0 / max(1, arr.size), dtype=np.float32)
    return arr / total


def _method(report: dict[str, Any], name: str) -> dict[str, Any]:
    for row in report.get("methods", []):
        if row.get("name") == name:
            return dict(row)
    return {}


def _uniform_all_routes(
    rows: list[dict[str, Any]],
    *,
    folds: int,
    seed: int,
    selection_metric: str,
) -> dict[str, Any]:
    config_names = sorted({name for row in rows for name in row.get("layer_risks", {})})
    labels = [float(row.get("error", 0.0)) for row in rows]
    confidence = [float(row.get("confidence_risk", 0.0)) for row in rows]
    evidence = [0.0] * len(rows)
    fused = [0.0] * len(rows)
    beta_by_row = [0.0] * len(rows)
    betas = list(default_betas())

    for fold in range(int(folds)):
        train = []
        test = []
        for index, row in enumerate(rows):
            bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
            (test if bucket == fold else train).append(index)
        if not train or not test:
            continue
        train_evidence = _standardized_average(rows, config_names, train, train)
        test_evidence = _standardized_average(rows, config_names, train, test)
        beta = _select_beta(labels, confidence, train, train_evidence, betas=betas, selection_metric=selection_metric)
        test_fused = _combine_standardized(
            [confidence[i] for i in train],
            train_evidence,
            [confidence[i] for i in test],
            test_evidence,
            beta,
        )
        for index, ev, fu in zip(test, test_evidence, test_fused):
            evidence[index] = float(ev)
            fused[index] = float(fu)
            beta_by_row[index] = float(beta)
    evidence_report = _full_risk_metrics(labels, evidence, review_budgets=(0.01, 0.05, 0.1, 0.2, 0.3))
    fused_report = _full_risk_metrics(labels, fused, review_budgets=(0.01, 0.05, 0.1, 0.2, 0.3))
    return {
        "num_configs": len(config_names),
        "evidence": evidence_report,
        "beta_counts": _counts([str(beta) for beta in beta_by_row]),
        **fused_report,
    }


def _standardized_average(rows: list[dict[str, Any]], configs: Sequence[str], train: Sequence[int], eval_indices: Sequence[int]) -> list[float]:
    if not configs:
        return [0.0 for _ in eval_indices]
    per_config = []
    for config in configs:
        train_values = [float(rows[i].get("layer_risks", {}).get(config, 0.0)) for i in train]
        eval_values = [float(rows[i].get("layer_risks", {}).get(config, 0.0)) for i in eval_indices]
        avg = mean(train_values)
        var = mean([(value - avg) ** 2 for value in train_values])
        std = math.sqrt(var) if var > 1e-12 else 1.0
        per_config.append([(value - avg) / std for value in eval_values])
    return [sum(values[pos] for values in per_config) / len(per_config) for pos in range(len(eval_indices))]


def _select_beta(
    labels: list[float],
    confidence: list[float],
    train: Sequence[int],
    train_evidence: list[float],
    *,
    betas: Sequence[float],
    selection_metric: str,
) -> float:
    train_labels = [labels[i] for i in train]
    train_conf = [confidence[i] for i in train]
    best: tuple[float, float, float] | None = None
    for beta in betas:
        scores = _combine_standardized(train_conf, train_evidence, train_conf, train_evidence, float(beta))
        ap = average_precision(train_labels, scores)
        auroc = roc_auc(train_labels, scores)
        metric = ap if selection_metric == "error_average_precision" else auroc
        candidate = (float(metric), float(ap), float(beta))
        if best is None or candidate > best:
            best = candidate
    return 0.0 if best is None else best[2]


def _counts(values: Sequence[str]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return [{"value": key, "count": counts[key]} for key in sorted(counts, key=lambda key: (-counts[key], key))]


def _summary(dataset_reports: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    names = [report["name"] for report in dataset_reports]
    by_variant = {
        variant: [next(item for item in report["variants"] if item["variant"] == variant) for report in dataset_reports]
        for variant in VARIANT_ORDER
    }
    for variant in VARIANT_ORDER:
        items = by_variant[variant]
        ok_items = [item for item in items if item.get("status") == "ok"]
        dataset_values = {
            name: (item.get("delta_ap") if item.get("status") == "ok" else None)
            for name, item in zip(names, items)
        }
        rows.append(
            {
                "variant": variant,
                "label": VARIANT_LABELS[variant],
                "question": VARIANT_QUESTIONS[variant],
                "status": "ok" if len(ok_items) == len(items) else items[0].get("status", "mixed"),
                "mean_delta_ap": mean([float(item["delta_ap"]) for item in ok_items]) if ok_items else None,
                "mean_ap": mean([float(item["error_average_precision"]) for item in ok_items]) if ok_items else None,
                "dataset_delta_ap": dataset_values,
                "note": items[0].get("reason", "") if not ok_items else "",
            }
        )
    return {
        "datasets": [
            {"name": report["name"], "num_samples": report["num_samples"], "error_rate": report["error_rate"], "report": report.get("report", "")}
            for report in dataset_reports
        ],
        "rows": rows,
    }


def _format_delta(value: float | None) -> str:
    if value is None:
        return "--"
    return f"{value:+.3f}"


def _markdown_table(summary: dict[str, Any]) -> str:
    datasets = [row["name"] for row in summary["datasets"]]
    header = ["Variant", "Question", "Mean ΔAP", *[f"{name} ΔAP" for name in datasets]]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in summary["rows"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["label"],
                    row["question"],
                    _format_delta(row["mean_delta_ap"]),
                    *[_format_delta(row["dataset_delta_ap"].get(name)) for name in datasets],
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _latex_table(summary: dict[str, Any]) -> str:
    datasets = [row["name"] for row in summary["datasets"]]
    short = {"AMBER-100": "AMB.", "Causal-100": "Causal", "Hallusion-100": "Hall.", "VSR": "VSR"}
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{Formula-level WEP ablation from stored Qwen token-map records. Values are AP gains over confidence. VSR uses the full stored split; AMBER-D, Causal-HalBench, and HallusionBench use 100-record token-map audits. The no-transport variant requires pre-transport source-token contributions that were not stored in these records.}",
        "\\label{tab:formula-ablation}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Variant & Tested component & Mean & "
        + " & ".join(short.get(name, name) for name in datasets)
        + " \\\\",
        "\\midrule",
    ]
    for row in summary["rows"]:
        vals = [_format_delta(row["mean_delta_ap"])] + [_format_delta(row["dataset_delta_ap"].get(name)) for name in datasets]
        label = row["label"].replace("&", "\\&")
        question = row["question"].replace("&", "\\&")
        lines.append(f"{label} & {question} & " + " & ".join(vals) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _slug(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


FAMILY_CONTROLLER_VARIANTS = ("unsigned", "no_gate", "uniform_layers", "all_visual", "full_wep")


def run_formula_family_controller(
    *,
    runs: Sequence[tuple[str, str | Path]] | None = FORMULA_RUNS,
    output_dir: str | Path = "runs/qwdc_formula_controller",
    folds: int = 5,
    seed: int = 0,
    selection_metric: str = "error_average_precision",
    min_train_gain: float = 0.0,
    confidence_ap_guard: float | None = None,
    low_error_rate_guard: float | None = None,
    low_error_confidence_ap_guard: float | None = None,
) -> dict[str, Any]:
    """Evaluate a guarded controller over formula-level route families.

    The controller chooses, on each training fold, among confidence and a small
    set of formula families. A family is used only if its training-fold metric
    improves over confidence by at least ``min_train_gain``; otherwise the fold
    falls back to confidence. This turns the formula ablation into a conservative
    method candidate instead of hard-coding one fragile formula.
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    runs = FORMULA_RUNS if runs is None else runs
    for name, path in runs:
        records = list(_read_records(Path(path)))
        report = _run_one_controller_dataset(
            name=name,
            records=records,
            folds=folds,
            seed=seed,
            selection_metric=selection_metric,
            min_train_gain=min_train_gain,
            confidence_ap_guard=confidence_ap_guard,
            low_error_rate_guard=low_error_rate_guard,
            low_error_confidence_ap_guard=low_error_confidence_ap_guard,
        )
        report_path = out / f"{_slug(name)}.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        reports.append({**report, "report": str(report_path)})
    summary = _controller_summary(reports)
    (out / "formula_family_controller_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "formula_family_controller_summary.md").write_text(_controller_markdown(summary), encoding="utf-8")
    return {"output_dir": str(out), "summary": summary}


def _run_one_controller_dataset(
    *,
    name: str,
    records: list[dict[str, Any]],
    folds: int,
    seed: int,
    selection_metric: str,
    min_train_gain: float,
    confidence_ap_guard: float | None,
    low_error_rate_guard: float | None,
    low_error_confidence_ap_guard: float | None,
) -> dict[str, Any]:
    if not records:
        raise ValueError(f"No usable token-map records for {name}")
    base_rows = [_base_row(record) for record in records]
    labels = [float(row["error"]) for row in base_rows]
    confidence = [float(row["confidence_risk"]) for row in base_rows]
    if all(isinstance(record.get("qwdc_formula_family_layer_risks"), dict) for record in records):
        family_rows = _family_rows_from_compact_records(records)
    else:
        family_rows = {
            variant: [_feature_row(record, variant=variant) for record in records]
            for variant in FAMILY_CONTROLLER_VARIANTS
            if variant != "uniform_layers"
        }
        family_rows["uniform_layers"] = [_feature_row(record, variant="full_wep") for record in records]
    scores = [0.0] * len(records)
    selected_family = [""] * len(records)
    selected_beta = [0.0] * len(records)
    folds_out = []

    for fold in range(int(folds)):
        train, test = [], []
        for index, row in enumerate(base_rows):
            bucket = _fold_bucket(str(row.get("sample_id", index)), seed=seed, folds=folds)
            (test if bucket == fold else train).append(index)
        if not train or not test:
            continue
        selected = _select_formula_family(
            labels,
            confidence,
            family_rows,
            train,
            selection_metric=selection_metric,
            min_train_gain=min_train_gain,
            confidence_ap_guard=confidence_ap_guard,
            low_error_rate_guard=low_error_rate_guard,
            low_error_confidence_ap_guard=low_error_confidence_ap_guard,
        )
        test_scores, beta = _apply_formula_family(selected, labels, confidence, family_rows, train, test, selection_metric=selection_metric)
        for index, score in zip(test, test_scores):
            scores[index] = float(score)
            selected_family[index] = selected["family"]
            selected_beta[index] = float(beta)
        folds_out.append({**selected, "fold": fold, "num_train": len(train), "num_test": len(test)})

    confidence_metrics = _full_risk_metrics(labels, confidence, review_budgets=(0.01, 0.05, 0.1, 0.2, 0.3))
    controller_metrics = _full_risk_metrics(labels, scores, review_budgets=(0.01, 0.05, 0.1, 0.2, 0.3))
    return {
        "name": name,
        "num_samples": len(records),
        "error_rate": mean(labels),
        "folds": int(folds),
        "seed": int(seed),
        "selection_metric": selection_metric,
        "min_train_gain": float(min_train_gain),
        "confidence_ap_guard": confidence_ap_guard,
        "low_error_rate_guard": low_error_rate_guard,
        "low_error_confidence_ap_guard": low_error_confidence_ap_guard,
        "confidence": confidence_metrics,
        "formula_family_controller": {
            **controller_metrics,
            "delta_ap": controller_metrics["error_average_precision"] - confidence_metrics["error_average_precision"],
            "delta_auroc": controller_metrics["error_auroc"] - confidence_metrics["error_auroc"],
        },
        "family_counts": _counts(selected_family),
        "beta_counts": _counts([str(beta) for beta in selected_beta]),
        "fold_details": folds_out,
    }


def _select_formula_family(
    labels: list[float],
    confidence: list[float],
    family_rows: dict[str, list[dict[str, Any]]],
    train: Sequence[int],
    *,
    selection_metric: str,
    min_train_gain: float,
    confidence_ap_guard: float | None,
    low_error_rate_guard: float | None,
    low_error_confidence_ap_guard: float | None,
) -> dict[str, Any]:
    train_labels = [labels[i] for i in train]
    train_conf = [confidence[i] for i in train]
    confidence_metric = _metric_value_for_selection(train_labels, train_conf, selection_metric)
    confidence_ap = average_precision(train_labels, train_conf)
    train_error_rate = mean(train_labels)
    best = {
        "family": "confidence",
        "train_metric": float(confidence_metric),
        "train_gain": 0.0,
        "train_confidence_ap": float(confidence_ap),
        "train_error_rate": float(train_error_rate),
        "selected_configs": [],
        "selected_k": 0,
        "selected_beta": 0.0,
    }
    if confidence_ap_guard is not None and confidence_ap >= float(confidence_ap_guard):
        best["guard_reason"] = f"confidence_ap>={float(confidence_ap_guard):.3f}"
        return best
    if (
        low_error_rate_guard is not None
        and low_error_confidence_ap_guard is not None
        and train_error_rate <= float(low_error_rate_guard)
        and confidence_ap >= float(low_error_confidence_ap_guard)
    ):
        best["guard_reason"] = (
            f"error_rate<={float(low_error_rate_guard):.3f} "
            f"and confidence_ap>={float(low_error_confidence_ap_guard):.3f}"
        )
        return best
    for family, rows in family_rows.items():
        if family == "uniform_layers":
            train_evidence = _standardized_average(rows, sorted({k for row in rows for k in row.get("layer_risks", {})}), train, train)
            beta = _select_beta(labels, confidence, train, train_evidence, betas=default_betas(), selection_metric=selection_metric)
            train_scores = _combine_standardized(train_conf, train_evidence, train_conf, train_evidence, beta)
            metric = _metric_value_for_selection(train_labels, train_scores, selection_metric)
            candidate = {
                "family": family,
                "train_metric": float(metric),
                "train_gain": float(metric - confidence_metric),
                "selected_configs": ["uniform_all_routes"],
                "selected_k": -1,
                "selected_beta": float(beta),
            }
        else:
            config_names = sorted({config for row in rows for config in row.get("layer_risks", {})})
            fold_k, chosen, beta, metric, train_ap, train_auroc = _select_ensemble_fit(
                rows,
                labels,
                confidence,
                list(train),
                config_names=config_names,
                top_k=0,
                candidate_ks=(1, 2, 3, 5, 8, 13, 21, 36),
                betas=default_betas(),
                selection_metric=selection_metric,
            )
            candidate = {
                "family": family,
                "train_metric": float(metric),
                "train_gain": float(metric - confidence_metric),
                "selected_configs": list(chosen),
                "selected_k": int(fold_k),
                "selected_beta": float(beta),
                "train_ap": float(train_ap),
                "train_auroc": float(train_auroc),
            }
        key = (candidate["train_metric"], candidate["train_gain"], -abs(float(candidate["selected_beta"])), candidate["family"])
        best_key = (best["train_metric"], best["train_gain"], -abs(float(best["selected_beta"])), best["family"])
        if candidate["train_gain"] >= float(min_train_gain) and key > best_key:
            best = candidate
    return best


def _family_rows_from_compact_records(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    families = {family: [] for family in FAMILY_CONTROLLER_VARIANTS if family != "uniform_layers"}
    families["uniform_layers"] = []
    for record in records:
        compact = record.get("qwdc_formula_family_layer_risks") or {}
        base = _base_row(record)
        per_family: dict[str, dict[str, float]] = {family: {} for family in families}
        for key, value in compact.items():
            if ":" not in str(key):
                continue
            family, route = str(key).split(":", 1)
            if family in per_family:
                per_family[family][route] = float(value)
            if family == "full_wep":
                per_family["uniform_layers"][route] = float(value)
        for family, risks in per_family.items():
            row = dict(base)
            row["layer_risks"] = risks
            families[family].append(row)
    return families


def _apply_formula_family(
    selected: dict[str, Any],
    labels: list[float],
    confidence: list[float],
    family_rows: dict[str, list[dict[str, Any]]],
    train: Sequence[int],
    test: Sequence[int],
    *,
    selection_metric: str,
) -> tuple[list[float], float]:
    family = str(selected["family"])
    if family == "confidence":
        return [confidence[i] for i in test], 0.0
    rows = family_rows[family]
    beta = float(selected.get("selected_beta", 0.0))
    if family == "uniform_layers":
        config_names = sorted({config for row in rows for config in row.get("layer_risks", {})})
        train_evidence = _standardized_average(rows, config_names, train, train)
        test_evidence = _standardized_average(rows, config_names, train, test)
    else:
        configs = [str(value) for value in selected.get("selected_configs", [])]
        train_evidence = _ensemble_scores(rows, list(train), list(train), configs)
        test_evidence = _ensemble_scores(rows, list(train), list(test), configs)
    test_scores = _combine_standardized(
        [confidence[i] for i in train],
        train_evidence,
        [confidence[i] for i in test],
        test_evidence,
        beta,
    )
    return test_scores, beta


def _metric_value_for_selection(labels: Sequence[float], scores: Sequence[float], selection_metric: str) -> float:
    y = [float(v) for v in labels]
    s = [float(v) for v in scores]
    if selection_metric == "error_average_precision":
        return average_precision(y, s)
    if selection_metric == "error_auroc":
        return roc_auc(y, s)
    return average_precision(y, s)


def _controller_summary(reports: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "datasets": [
            {
                "name": report["name"],
                "num_samples": report["num_samples"],
                "error_rate": report["error_rate"],
                "confidence_ap": report["confidence"]["error_average_precision"],
                "controller_ap": report["formula_family_controller"]["error_average_precision"],
                "delta_ap": report["formula_family_controller"]["delta_ap"],
                "delta_auroc": report["formula_family_controller"]["delta_auroc"],
                "family_counts": report["family_counts"],
                "report": report.get("report", ""),
            }
            for report in reports
        ],
        "mean_delta_ap": mean([report["formula_family_controller"]["delta_ap"] for report in reports]),
        "mean_delta_auroc": mean([report["formula_family_controller"]["delta_auroc"] for report in reports]),
    }


def _controller_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Dataset | n | Confidence AP | Controller AP | ΔAP | ΔAUROC | Selected families |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary["datasets"]:
        families = ", ".join(f"{item['value']}:{item['count']}" for item in row.get("family_counts", []))
        lines.append(
            f"| {row['name']} | {row['num_samples']} | {row['confidence_ap']:.3f} | "
            f"{row['controller_ap']:.3f} | {row['delta_ap']:+.3f} | {row['delta_auroc']:+.3f} | {families} |"
        )
    lines.append("")
    lines.append(f"Mean ΔAP: {summary['mean_delta_ap']:+.3f}")
    lines.append(f"Mean ΔAUROC: {summary['mean_delta_auroc']:+.3f}")
    return "\n".join(lines) + "\n"


__all__ = ["run_formula_ablation", "run_formula_family_controller"]
