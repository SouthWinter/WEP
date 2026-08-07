"""CLI for artifact-aware QWDC weight sweep."""

from __future__ import annotations

import argparse

from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions
from recap.qwdc_witness_artifact_weight_sweep import parse_presets, run_weight_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep artifact-aware QWDC selection weights.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--presets-json", default="")
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence-bins", type=int, default=10)
    parser.add_argument("--min-slice-size", type=int, default=20)
    parser.add_argument("--high-confidence-fraction", type=float, default=0.1)
    parser.add_argument("--high-confidence-fractions", default="0.1,0.2,0.3,0.5,0.7,1.0")
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--near-perfect-threshold", type=float, default=0.995)
    parser.add_argument("--no-reports", action="store_true")
    args = parser.parse_args()

    report = run_weight_sweep(
        features_path=args.features,
        output_dir=args.output_dir,
        presets=parse_presets(args.presets_json or None),
        betas=parse_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        confidence_bins=args.confidence_bins,
        min_slice_size=args.min_slice_size,
        high_confidence_fraction=args.high_confidence_fraction,
        high_confidence_fractions=parse_fractions(args.high_confidence_fractions, default=(0.1, 0.2, 0.3, 0.5, 0.7, 1.0)),
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        near_perfect_threshold=args.near_perfect_threshold,
        write_reports=not args.no_reports,
    )
    print(report)


if __name__ == "__main__":
    main()
