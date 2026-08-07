"""CLI for feature-conditioned QWDC witness routing."""

from __future__ import annotations

import argparse

from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions
from recap.qwdc_witness_feature_router import parse_router_specs, run_feature_router, write_feature_router_tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Run feature-conditioned QWDC witness routing.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run")
    run.add_argument("--features", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--router-specs", default="")
    run.add_argument("--betas", default="")
    run.add_argument("--folds", type=int, default=5)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--selection-metric", default="error_average_precision")
    run.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    run.add_argument("--high-confidence-fractions", default="0.1,0.2,0.3,0.5,0.7,1.0")
    run.add_argument("--min-bucket-train", type=int, default=100)
    run.add_argument("--min-bucket-gain", type=float, default=0.0)
    run.add_argument("--max-bucket-train-metric", type=float, default=0.995)
    run.add_argument("--max-bucket-train-auroc", type=float, default=0.995)

    tables = sub.add_parser("tables")
    tables.add_argument("--report", required=True)
    tables.add_argument("--output-dir", required=True)

    args = parser.parse_args()
    if args.cmd == "run":
        report = run_feature_router(
            features_path=args.features,
            output_path=args.output,
            router_specs=parse_router_specs(args.router_specs),
            betas=parse_betas(args.betas),
            folds=args.folds,
            seed=args.seed,
            selection_metric=args.selection_metric,
            review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
            high_confidence_fractions=parse_fractions(args.high_confidence_fractions, default=(0.1, 0.2, 0.3, 0.5, 0.7, 1.0)),
            min_bucket_train=args.min_bucket_train,
            min_bucket_gain=args.min_bucket_gain,
            max_bucket_train_metric=args.max_bucket_train_metric,
            max_bucket_train_auroc=args.max_bucket_train_auroc,
        )
        print({"output": args.output, "num_samples": report["num_samples"], "router_specs": report["router_specs"]})
    else:
        summary = write_feature_router_tables(args.report, args.output_dir)
        print(summary)


if __name__ == "__main__":
    main()
