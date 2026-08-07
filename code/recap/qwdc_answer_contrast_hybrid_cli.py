"""CLI for answer-contrast specialist hybrid evaluation."""

from __future__ import annotations

import argparse

from recap.qwdc_answer_contrast_hybrid import run_answer_contrast_hybrid
from recap.qwdc_selective import parse_fractions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run answer-contrast specialist hybrid.")
    parser.add_argument("--base-features", required=True)
    parser.add_argument("--contrast-features", required=True)
    parser.add_argument("--route-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-prefixes", default="omission::,dual::")
    parser.add_argument("--yes-prefixes", default="fabrication::,dual::")
    parser.add_argument("--gammas", default="0,0.1,0.25,0.5,1.0")
    parser.add_argument("--folds", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="top_10_precision")
    parser.add_argument("--specialist-metric", default="top_10_precision")
    parser.add_argument("--min-train-metric-gain", type=float, default=0.0)
    parser.add_argument("--max-omission-metric-loss", type=float, default=1.0)
    parser.add_argument("--max-fabrication-metric-loss", type=float, default=1.0)
    parser.add_argument("--min-risk-slice-train", type=int, default=100)
    parser.add_argument("--specialist-score-name", choices=["qwdc", "fused"], default="fused")
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    args = parser.parse_args()
    report = run_answer_contrast_hybrid(
        base_features_path=args.base_features,
        contrast_features_path=args.contrast_features,
        route_report_path=args.route_report,
        output_path=args.output,
        no_prefixes=[value.strip() for value in args.no_prefixes.split(",") if value.strip()],
        yes_prefixes=[value.strip() for value in args.yes_prefixes.split(",") if value.strip()],
        gammas=parse_fractions(args.gammas, default=(0.0, 0.1, 0.25, 0.5, 1.0)),
        folds=args.folds or None,
        seed=args.seed,
        selection_metric=args.selection_metric,
        specialist_metric=args.specialist_metric,
        min_train_metric_gain=args.min_train_metric_gain,
        max_omission_metric_loss=args.max_omission_metric_loss,
        max_fabrication_metric_loss=args.max_fabrication_metric_loss,
        min_risk_slice_train=args.min_risk_slice_train,
        specialist_score_name=args.specialist_score_name,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
    )
    print({"output": args.output, "num_samples": report["num_samples"], "selection_counts": report["selection_counts"]})


if __name__ == "__main__":
    main()
