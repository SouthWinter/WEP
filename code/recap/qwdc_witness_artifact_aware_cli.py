"""CLI for artifact-aware QWDC witness selection."""

from __future__ import annotations

import argparse

from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions
from recap.qwdc_witness_artifact_aware import parse_weights, run_artifact_aware


def main() -> None:
    parser = argparse.ArgumentParser(description="Run artifact-aware QWDC witness-route selection.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sweep-csv", default="")
    parser.add_argument("--leave-group-out-csv", default="")
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--high-confidence-fractions", default="0.1,0.2,0.3,0.5,0.7,1.0")
    parser.add_argument("--confidence-bins", type=int, default=10)
    parser.add_argument("--min-slice-size", type=int, default=20)
    parser.add_argument("--high-confidence-fraction", type=float, default=0.1)
    parser.add_argument("--near-perfect-threshold", type=float, default=0.995)
    parser.add_argument("--weights", default="")
    args = parser.parse_args()

    report = run_artifact_aware(
        features_path=args.features,
        output_path=args.output,
        sweep_csv_path=args.sweep_csv or None,
        leave_group_out_csv_path=args.leave_group_out_csv or None,
        betas=parse_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        high_confidence_fractions=parse_fractions(args.high_confidence_fractions, default=(0.1, 0.2, 0.3, 0.5)),
        confidence_bins=args.confidence_bins,
        min_slice_size=args.min_slice_size,
        high_confidence_fraction=args.high_confidence_fraction,
        near_perfect_threshold=args.near_perfect_threshold,
        selection_weights=parse_weights(args.weights),
    )
    print(report)


if __name__ == "__main__":
    main()
