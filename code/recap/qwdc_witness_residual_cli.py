"""CLI for confidence-anchored witness residual risk."""

from __future__ import annotations

import argparse

from recap.qwdc_selective import parse_fractions
from recap.qwdc_witness_residual import DEFAULT_BETAS, DEFAULT_TAUS, run_witness_residual


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate confidence-anchored witness residual risk.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--route-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--witness-source", default="consistent", choices=["consistent", "bucket_consistent"])
    parser.add_argument("--slice-field", default="group")
    parser.add_argument("--betas", default="0,0.1,0.25,0.5,1,2,4")
    parser.add_argument("--taus", default="0,0.05,0.1,0.2,0.3")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="error_average_precision")
    parser.add_argument("--calibration", default="global_z", choices=["global_z", "slice_z"])
    parser.add_argument("--residual-mode", default="score_delta", choices=["score_delta", "rank_delta"])
    parser.add_argument("--min-beta-gain", type=float, default=0.0)
    parser.add_argument("--min-slice-train", type=int, default=100)
    parser.add_argument("--min-slice-val", type=int, default=40)
    parser.add_argument("--min-slice-errors", type=int, default=5)
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--coverages", default="0.5,0.7,0.8,0.9,0.95")
    args = parser.parse_args()

    report = run_witness_residual(
        features_path=args.features,
        route_report_path=args.route_report,
        output_path=args.output,
        witness_source=args.witness_source,
        slice_field=args.slice_field,
        beta_grid=parse_fractions(args.betas, default=DEFAULT_BETAS),
        tau_grid=parse_fractions(args.taus, default=DEFAULT_TAUS),
        folds=args.folds,
        inner_folds=args.inner_folds,
        seed=args.seed,
        selection_metric=args.selection_metric,
        calibration=args.calibration,
        residual_mode=args.residual_mode,
        min_beta_gain=args.min_beta_gain,
        min_slice_train=args.min_slice_train,
        min_slice_val=args.min_slice_val,
        min_slice_errors=args.min_slice_errors,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        coverages=parse_fractions(args.coverages, default=(0.5, 0.7, 0.8, 0.9, 0.95)),
    )
    methods = {method["name"]: method for method in report.get("methods", [])}
    residual = methods.get("witness_residual", {})
    print(
        {
            "output": args.output,
            "num_samples": report.get("num_samples", 0),
            "base_accuracy": report.get("base_accuracy", 0.0),
            "residual_ap": residual.get("error_average_precision", 0.0),
            "residual_auroc": residual.get("error_auroc", 0.0),
            "beta_counts": report.get("beta_counts", []),
        }
    )


if __name__ == "__main__":
    main()
