"""CLI for candidate-contrastive QWDC witness margin experiments."""

from __future__ import annotations

import argparse

from recap.qwdc_candidate_contrast import extract_candidate_contrast_rows, run_candidate_contrast_analysis
from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions


def main() -> None:
    parser = argparse.ArgumentParser(description="Candidate-contrastive QWDC witness margin tools.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract")
    extract.add_argument("--input", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--families", default="")

    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--features", required=True)
    analyze.add_argument("--output", required=True)
    analyze.add_argument("--betas", default="")
    analyze.add_argument("--folds", type=int, default=5)
    analyze.add_argument("--seed", type=int, default=0)
    analyze.add_argument("--selection-metric", default="top_10_precision")
    analyze.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    analyze.add_argument("--high-confidence-fractions", default="0.3,0.5")

    args = parser.parse_args()
    if args.command == "extract":
        families = [value.strip() for value in args.families.split(",") if value.strip()] or None
        summary = extract_candidate_contrast_rows(args.input, args.output, families=families)
        print(
            {
                "input": summary["input"],
                "output": summary["output"],
                "num_samples": summary["num_samples"],
                "num_skipped": summary["num_skipped"],
                "num_configs": summary["num_configs"],
                "families": summary["families"],
            }
        )
        return

    report = run_candidate_contrast_analysis(
        features_path=args.features,
        output_path=args.output,
        betas=parse_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        selection_metric=args.selection_metric,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        high_confidence_fractions=parse_fractions(args.high_confidence_fractions, default=(0.3, 0.5)),
    )
    print({"output": args.output, "num_samples": report["num_samples"]})


if __name__ == "__main__":
    main()
