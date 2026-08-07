"""Paper assets for LLaVA confidence/QWDC fusion results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DATASET_ORDER = ("AMBER-D", "Causal-HalBench", "VSR")


def build_llava_paper_assets(
    *,
    summary_json: str | Path,
    output_dir: str | Path,
    model_name: str = "LLaVA",
    file_prefix: str = "llava",
) -> dict[str, Any]:
    summary = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    table = output / f"{file_prefix}_fusion_ci_table.tex"
    ci_png = output / f"{file_prefix}_fusion_delta_ci.png"
    ci_pdf = output / f"{file_prefix}_fusion_delta_ci.pdf"
    top_png = output / f"{file_prefix}_top_risk_complementarity.png"
    top_pdf = output / f"{file_prefix}_top_risk_complementarity.pdf"
    bin_png = output / f"{file_prefix}_ambiguous_bin_ap.png"
    bin_pdf = output / f"{file_prefix}_ambiguous_bin_ap.pdf"
    readme = output / f"{file_prefix.upper()}_QWDC_PAPER_ASSETS.md"

    table.write_text(_fusion_ci_table(summary), encoding="utf-8")
    _plot_delta_ci(summary, ci_png, ci_pdf)
    _plot_top_risk(summary, top_png, top_pdf)
    _plot_ambiguous_bin(summary, bin_png, bin_pdf)
    readme.write_text(
        _readme(
            table=table,
            ci_png=ci_png,
            top_png=top_png,
            bin_png=bin_png,
            summary_json=Path(summary_json),
            model_name=model_name,
        ),
        encoding="utf-8",
    )
    return {
        "table": str(table),
        "fusion_delta_ci_png": str(ci_png),
        "fusion_delta_ci_pdf": str(ci_pdf),
        "top_risk_png": str(top_png),
        "top_risk_pdf": str(top_pdf),
        "ambiguous_bin_png": str(bin_png),
        "ambiguous_bin_pdf": str(bin_pdf),
        "summary": str(readme),
    }


def _fusion_ci_table(summary: dict[str, dict[str, Any]]) -> str:
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Dataset & Error rate & $\Delta$AP & $\Delta$AUROC & Selected $\beta$ \\",
        r"\midrule",
    ]
    for dataset in DATASET_ORDER:
        row = summary[dataset]
        beta = _majority_beta(row["beta_by_fold"])
        lines.append(
            f"{_tex(dataset)} & {_num(row['error_rate'])} & "
            f"{_ci(row, 'ap_delta')} & {_ci(row, 'auroc_delta')} & {beta:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def _plot_delta_ci(summary: dict[str, dict[str, Any]], png_path: Path, pdf_path: Path) -> None:
    plt = _plt()
    import numpy as np

    datasets = [name for name in DATASET_ORDER if name in summary]
    metrics = [("ap_delta", "AP"), ("auroc_delta", "AUROC")]
    x = np.arange(len(datasets))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    colors = ["#2f7f77", "#c65f2e"]
    for idx, (offset, (key, label)) in enumerate(zip((-width / 2, width / 2), metrics, strict=True)):
        values = [summary[name][key] for name in datasets]
        lows = [summary[name][f"{key}_ci95"][0] for name in datasets]
        highs = [summary[name][f"{key}_ci95"][1] for name in datasets]
        yerr = [[value - low for value, low in zip(values, lows, strict=True)], [high - value for value, high in zip(values, highs, strict=True)]]
        ax.bar(x + offset, values, width, yerr=yerr, capsize=4, label=label, color=colors[idx])
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_ylabel("Fusion gain over confidence")
    ax.set_xticks(x, datasets)
    ax.legend(frameon=False, ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.8)
    fig.tight_layout()
    _save(fig, png_path, pdf_path)


def _plot_top_risk(summary: dict[str, dict[str, Any]], png_path: Path, pdf_path: Path) -> None:
    plt = _plt()
    import numpy as np

    datasets = [name for name in DATASET_ORDER if name in summary]
    methods = [
        ("top5_confidence_precision", "Confidence", "#8b8b8b"),
        ("top5_qwdc_precision", "QWDC", "#4b78a8"),
        ("top5_fusion_precision", "Fusion", "#c65f2e"),
    ]
    x = np.arange(len(datasets))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for idx, (key, label, color) in enumerate(methods):
        values = [summary[name][key] for name in datasets]
        ax.bar(x + (idx - 1) * width, values, width, label=label, color=color)
    ax.set_ylabel("Error precision in top 5% risk")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(x, datasets)
    ax.legend(frameon=False, ncols=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.8)
    fig.tight_layout()
    _save(fig, png_path, pdf_path)


def _plot_ambiguous_bin(summary: dict[str, dict[str, Any]], png_path: Path, pdf_path: Path) -> None:
    plt = _plt()
    import numpy as np

    datasets = [name for name in DATASET_ORDER if name in summary]
    methods = [
        ("ambiguous_bin_confidence_ap", "Confidence", "#8b8b8b"),
        ("ambiguous_bin_qwdc_ap", "QWDC", "#4b78a8"),
        ("ambiguous_bin_fusion_ap", "Fusion", "#c65f2e"),
    ]
    x = np.arange(len(datasets))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for idx, (key, label, color) in enumerate(methods):
        values = [summary[name][key] for name in datasets]
        ax.bar(x + (idx - 1) * width, values, width, label=label, color=color)
    ax.set_ylabel("AP in lowest-confidence bin")
    ax.set_ylim(0.0, 0.8)
    ax.set_xticks(x, datasets)
    ax.legend(frameon=False, ncols=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.8)
    fig.tight_layout()
    _save(fig, png_path, pdf_path)


def _readme(
    *,
    table: Path,
    ci_png: Path,
    top_png: Path,
    bin_png: Path,
    summary_json: Path,
    model_name: str,
) -> str:
    return "\n".join(
        [
            f"# {model_name} QWDC Paper Assets",
            "",
            f"- Source summary: `{summary_json}`",
            f"- Main CI table: `{table.name}`",
            f"- Fusion delta CI figure: `{ci_png.name}`",
            f"- Top-risk complementarity figure: `{top_png.name}`",
            f"- Ambiguous-bin AP figure: `{bin_png.name}`",
            "",
            f"These assets compare held-out confidence/QWDC fusion against confidence-only risk for {model_name}.",
            "",
        ]
    )


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )
    return plt


def _save(fig: Any, png_path: Path, pdf_path: Path) -> None:
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def _ci(row: dict[str, Any], key: str) -> str:
    low, high = row[f"{key}_ci95"]
    return f"{row[key]:+.3f} [{low:+.3f}, {high:+.3f}]"


def _num(value: float) -> str:
    return f"{float(value):.3f}"


def _majority_beta(values: list[float]) -> float:
    counts: dict[float, int] = {}
    for value in values:
        counts[float(value)] = counts.get(float(value), 0) + 1
    return max(counts.items(), key=lambda item: (item[1], item[0]))[0]


def _tex(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )
