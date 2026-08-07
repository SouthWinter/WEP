"""CLI for confidence/QWDC complementarity diagnostics."""

from __future__ import annotations

import argparse

from recap.qwdc_complementarity import write_complementarity_report
from recap.qwdc_confidence_fusion_report import parse_fusion_betas


def main() -> None:
    parser = argparse.ArgumentParser(description="Build confidence/QWDC complementarity diagnostics.")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence-bins", type=int, default=5)
    parser.add_argument("--examples", type=int, default=20)
    args = parser.parse_args()
    report = write_complementarity_report(
        scores_path=args.scores,
        output_path=args.output,
        betas=parse_fusion_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        confidence_bins=args.confidence_bins,
        examples=args.examples,
    )
    summary = {
        "num_samples": report.get("num_samples", 0),
        "error_rate": report.get("error_rate", 0.0),
        "top_risk_overlap": report.get("top_risk_overlap", [])[:2],
        "output": args.output,
    }
    print(summary)


if __name__ == "__main__":
    main()
