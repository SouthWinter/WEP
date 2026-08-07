"""CLI for the validation-gated general hallucination detector."""

from __future__ import annotations

import argparse

from recap.qwdc_general_detector import DEFAULT_CANDIDATES, run_general_detector
from recap.qwdc_selective import parse_fractions


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a validation-gated QWDC hallucination detector.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--route-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--candidates", default=",".join(DEFAULT_CANDIDATES))
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="error_average_precision")
    parser.add_argument("--min-gain", type=float, default=0.01)
    parser.add_argument("--fallback-method", default="confidence")
    parser.add_argument("--score-calibration", default="percentile", choices=["percentile", "none"])
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--coverages", default="0.5,0.7,0.8,0.9,0.95")
    args = parser.parse_args()

    report = run_general_detector(
        features_path=args.features,
        route_report_path=args.route_report,
        output_path=args.output,
        candidates=[value.strip() for value in args.candidates.split(",") if value.strip()],
        folds=args.folds,
        seed=args.seed,
        selection_metric=args.selection_metric,
        min_gain=args.min_gain,
        fallback_method=args.fallback_method,
        score_calibration=args.score_calibration,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        coverages=parse_fractions(args.coverages, default=(0.5, 0.7, 0.8, 0.9, 0.95)),
    )
    methods = {method["name"]: method for method in report.get("methods", [])}
    portfolio = methods.get("validation_gated_portfolio", {})
    print(
        {
            "output": args.output,
            "num_samples": report.get("num_samples", 0),
            "base_accuracy": report.get("base_accuracy", 0.0),
            "portfolio_ap": portfolio.get("error_average_precision", 0.0),
            "portfolio_auroc": portfolio.get("error_auroc", 0.0),
            "method_counts": report.get("method_counts", []),
        }
    )


if __name__ == "__main__":
    main()
