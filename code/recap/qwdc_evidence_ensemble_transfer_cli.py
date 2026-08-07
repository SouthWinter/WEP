"""CLI for cross-dataset top-k evidence-ensemble transfer."""

from __future__ import annotations

import argparse

from recap.qwdc_comparison_baselines_cli import _parse_pairs
from recap.qwdc_evidence_ensemble_transfer import write_evidence_ensemble_transfer_report
from recap.qwdc_fusion import parse_betas


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cross-dataset evidence-ensemble transfer.")
    parser.add_argument("--features", action="append", required=True, help="NAME=PATH. Can be repeated.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=0, help="Fixed top-k; 0 uses --top-k-rule.")
    parser.add_argument("--top-k-rule", default="select", choices=["sqrt", "log2", "select"])
    parser.add_argument("--top-k-candidates", default="1,2,3,5,8,13,21,36")
    parser.add_argument("--betas", default="")
    parser.add_argument("--selection-metric", default="error_average_precision")
    args = parser.parse_args()

    report = write_evidence_ensemble_transfer_report(
        _parse_pairs(args.features),
        output_path=args.output,
        top_k=args.top_k if args.top_k > 0 else None,
        top_k_rule=args.top_k_rule,
        top_k_candidates=[int(value.strip()) for value in args.top_k_candidates.split(",") if value.strip()],
        betas=parse_betas(args.betas),
        selection_metric=args.selection_metric,
    )
    print(
        {
            "summary": report["summary_path"],
            "json": report["json_path"],
            "num_rows": len(report["rows"]),
            "by_scope": report["by_scope"],
        }
    )


if __name__ == "__main__":
    main()
