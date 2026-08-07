"""Generate paper-ready LaTeX tables from QWDC portfolio summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def _load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _fmt(value: float, digits: int = 3, signed: bool = False) -> str:
    spec = f"+.{digits}f" if signed else f".{digits}f"
    return format(float(value), spec)


def _pct(value: float, digits: int = 1) -> str:
    return f"{100.0 * float(value):.{digits}f}\\%"


def _escape_latex(text: object) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    escaped = str(text)
    for old, new in replacements.items():
        escaped = escaped.replace(old, new)
    return escaped


def _split_name(name: str) -> tuple[str, str]:
    if "-" not in name:
        return name, ""
    model, dataset = name.split("-", 1)
    return model, dataset


def _model_label(model: str) -> str:
    labels = {
        "Qwen": "Qwen3-VL-8B",
        "LLaVA": "LLaVA-1.5-7B",
        "InternVL": "InternVL3.5-8B",
    }
    return labels.get(model, model)


def _dataset_label(dataset: str) -> str:
    labels = {
        "AMBER": "AMBER-D",
        "Causal": "Causal-HalBench",
        "VSR": "VSR",
    }
    return labels.get(dataset, dataset)


def _portfolio_label(portfolio: str) -> str:
    labels = {
        "fused_selected": "Fused",
        "qwdc_selected_fallback": "QWDC fallback",
        "stability_gated_fused": "Stability-gated",
    }
    return labels.get(portfolio, portfolio.replace("_", " "))


def _latex_table(
    caption: str,
    label: str,
    columns: str,
    header: str,
    rows: Iterable[str],
    size: str = r"\small",
) -> str:
    body = "\n".join(rows)
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            size,
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            rf"\begin{{tabular}}{{{columns}}}",
            r"\toprule",
            header,
            r"\midrule",
            body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def main_results_table(summary_rows: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for row in summary_rows:
        model, dataset = _split_name(row["name"])
        rows.append(
            " & ".join(
                [
                    _escape_latex(_model_label(model)),
                    _escape_latex(_dataset_label(dataset)),
                    str(int(row["num_samples"])),
                    _portfolio_label(row["portfolio"]),
                    _fmt(row["confidence_ap"]),
                    _fmt(row["fused_ap"]),
                    _fmt(row["ap_delta"], signed=True),
                    _fmt(row["auroc_delta"], signed=True),
                ]
            )
            + r" \\"
        )
    return _latex_table(
        caption=(
            "Held-out error detection results. AP and AUROC are computed for "
            "detecting incorrect current answers; positive deltas are relative "
            "to confidence-only risk."
        ),
        label="tab:qwdc-main-results",
        columns="llrlllll",
        header=(
            r"Model & Dataset & $n$ & Portfolio & Conf. AP & Method AP & "
            r"$\Delta$AP & $\Delta$AUROC \\"
        ),
        rows=rows,
    )


def ablation_table(ablation_rows: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for row in ablation_rows:
        model, dataset = _split_name(row["name"])
        rows.append(
            " & ".join(
                [
                    _escape_latex(_model_label(model)),
                    _escape_latex(_dataset_label(dataset)),
                    _fmt(row["original_qwdc_scalar_ap_delta"], signed=True),
                    _fmt(row["qwdc_selected_fused_ap_delta"], signed=True),
                    _fmt(row["fused_selected_fused_ap_delta"], signed=True),
                    _fmt(row["stability_gated_fused_ap_delta"], signed=True),
                ]
            )
            + r" \\"
        )
    return _latex_table(
        caption=(
            "Component ablation in AP delta over confidence-only risk. "
            "The original scalar QWDC score is weak; the final method uses "
            "held-out route selection with stability gating."
        ),
        label="tab:qwdc-ablation",
        columns="llllll",
        header=(
            r"Model & Dataset & Scalar QWDC & QWDC-fused & Fused-selected & "
            r"Final \\"
        ),
        rows=rows,
    )


def review_budget_table(review_report: dict[str, Any], budgets: tuple[float, ...] = (0.05, 0.10)) -> str:
    rows_by_name: dict[str, dict[float, dict[str, Any]]] = {}
    for row in review_report.get("rows", []):
        if any(abs(float(row["budget"]) - budget) < 1e-9 for budget in budgets):
            rows_by_name.setdefault(row["name"], {})[float(row["budget"])] = row

    rows: list[str] = []
    for name in sorted(rows_by_name):
        model, dataset = _split_name(name)
        pieces = [
            _escape_latex(_model_label(model)),
            _escape_latex(_dataset_label(dataset)),
        ]
        for budget in budgets:
            row = rows_by_name[name][budget]
            pieces.extend(
                [
                    _fmt(row["confidence_precision"]),
                    _fmt(row["method_precision"]),
                    _fmt(row["precision_delta"], signed=True),
                ]
            )
        rows.append(" & ".join(pieces) + r" \\")

    budget_headers = " & ".join(
        [
            rf"Conf. P@{int(budget * 100)} & Method P@{int(budget * 100)} & "
            rf"$\Delta$P@{int(budget * 100)}"
            for budget in budgets
        ]
    )
    return _latex_table(
        caption=(
            "Review-budget precision when only the highest-risk predictions "
            "are inspected. The method improves high-priority triage over "
            "confidence-only ranking."
        ),
        label="tab:qwdc-review-budget",
        columns="ll" + "lll" * len(budgets),
        header=rf"Model & Dataset & {budget_headers} \\",
        rows=rows,
        size=r"\scriptsize",
    )


def generate_tables(
    summary_json: str | Path,
    ablation_json: str | Path,
    review_json: str | Path,
) -> str:
    sections = [
        "% Auto-generated by recap.qwdc_paper_tables.",
        "% Requires \\usepackage{booktabs}.",
        "",
        main_results_table(_load_json(summary_json)),
        "",
        ablation_table(_load_json(ablation_json)),
        "",
        review_budget_table(_load_json(review_json)),
        "",
    ]
    return "\n".join(sections)


def write_tables(
    summary_json: str | Path,
    ablation_json: str | Path,
    review_json: str | Path,
    output: str | Path,
) -> Path:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        generate_tables(summary_json, ablation_json, review_json),
        encoding="utf-8",
    )
    return output_path
