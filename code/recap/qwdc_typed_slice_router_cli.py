"""CLI for typed slice routing between confidence and witness risk."""

from __future__ import annotations

import argparse

from recap.qwdc_selective import parse_fractions
from recap.qwdc_typed_slice_router import run_typed_slice_router


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate typed slice routing for QWDC triage.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--route-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--slice-field", default="group")
    parser.add_argument("--witness-source", default="consistent", choices=["consistent", "bucket_consistent"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="top_10_precision")
    parser.add_argument("--min-slice-train", type=int, default=100)
    parser.add_argument("--min-slice-val", type=int, default=40)
    parser.add_argument("--min-slice-errors", type=int, default=5)
    parser.add_argument("--min-witness-gain", type=float, default=0.0)
    parser.add_argument("--fallback-method", default="confidence", choices=["confidence", "witness"])
    parser.add_argument("--score-calibration", default="slice_z", choices=["none", "global_z", "slice_z", "witness_to_confidence_slice_z"])
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--coverages", default="0.5,0.7,0.8,0.9,0.95")
    args = parser.parse_args()

    report = run_typed_slice_router(
        features_path=args.features,
        route_report_path=args.route_report,
        output_path=args.output,
        slice_field=args.slice_field,
        witness_source=args.witness_source,
        folds=args.folds,
        inner_folds=args.inner_folds,
        seed=args.seed,
        selection_metric=args.selection_metric,
        min_slice_train=args.min_slice_train,
        min_slice_val=args.min_slice_val,
        min_slice_errors=args.min_slice_errors,
        min_witness_gain=args.min_witness_gain,
        fallback_method=args.fallback_method,
        score_calibration=args.score_calibration,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        coverages=parse_fractions(args.coverages, default=(0.5, 0.7, 0.8, 0.9, 0.95)),
    )
    methods = {method["name"]: method for method in report.get("methods", [])}
    typed = methods.get("typed_slice_router", {})
    print(
        {
            "output": args.output,
            "num_samples": report.get("num_samples", 0),
            "base_accuracy": report.get("base_accuracy", 0.0),
            "typed_ap": typed.get("error_average_precision", 0.0),
            "typed_auroc": typed.get("error_auroc", 0.0),
            "method_counts": report.get("method_counts", []),
        }
    )


if __name__ == "__main__":
    main()
