"""CLI for consistency-guarded polarity routing."""

from __future__ import annotations

import argparse

from recap.qwdc_fusion import parse_betas
from recap.qwdc_polarity_guard import run_polarity_consistency_guard
from recap.qwdc_selective import parse_fractions
from recap.qwdc_witness_feature_router import parse_router_specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run consistency-guarded polarity QWDC routing.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--router-specs", default="pred_answer,confidence:5+pred_answer")
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="error_average_precision")
    parser.add_argument("--router-selection-method", choices=["qwdc", "fused"], default="fused")
    parser.add_argument("--min-router-gain", type=float, default=0.0)
    parser.add_argument("--min-non-global-folds", type=int, default=2)
    parser.add_argument("--min-bucket-train", type=int, default=100)
    parser.add_argument("--min-bucket-gain", type=float, default=0.0)
    parser.add_argument("--max-bucket-train-metric", type=float, default=0.995)
    parser.add_argument("--max-bucket-train-auroc", type=float, default=0.995)
    parser.add_argument("--bucket-level-guard", action="store_true")
    parser.add_argument("--min-bucket-val", type=int, default=40)
    parser.add_argument("--min-bucket-val-gain", type=float, default=0.0)
    parser.add_argument("--max-bucket-val-metric", type=float, default=0.995)
    parser.add_argument("--max-bucket-val-auroc", type=float, default=0.995)
    parser.add_argument("--allow-bucket-without-consistency", action="store_true")
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--high-confidence-fractions", default="0.1,0.2,0.3,0.5,0.7,1.0")
    args = parser.parse_args()

    report = run_polarity_consistency_guard(
        features_path=args.features,
        output_path=args.output,
        router_specs=parse_router_specs(args.router_specs),
        betas=parse_betas(args.betas),
        folds=args.folds,
        inner_folds=args.inner_folds,
        seed=args.seed,
        selection_metric=args.selection_metric,
        router_selection_method=args.router_selection_method,
        min_router_gain=args.min_router_gain,
        min_non_global_folds=args.min_non_global_folds,
        min_bucket_train=args.min_bucket_train,
        min_bucket_gain=args.min_bucket_gain,
        max_bucket_train_metric=args.max_bucket_train_metric,
        max_bucket_train_auroc=args.max_bucket_train_auroc,
        bucket_level_guard=args.bucket_level_guard,
        min_bucket_val=args.min_bucket_val,
        min_bucket_val_gain=args.min_bucket_val_gain,
        max_bucket_val_metric=args.max_bucket_val_metric,
        max_bucket_val_auroc=args.max_bucket_val_auroc,
        bucket_guard_requires_consistency=not args.allow_bucket_without_consistency,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        high_confidence_fractions=parse_fractions(args.high_confidence_fractions, default=(0.1, 0.2, 0.3, 0.5, 0.7, 1.0)),
    )
    print(
        {
            "output": args.output,
            "num_samples": report["num_samples"],
            "consistent_enabled": report["consistent_enabled"],
            "non_global_fold_count": report["non_global_fold_count"],
            "bucket_level_guard": report["bucket_level_guard"],
            "bucket_guard_enabled": report["bucket_guard_enabled"],
            "bucket_activations": len(report.get("bucket_guard_audit", [])),
        }
    )


if __name__ == "__main__":
    main()
