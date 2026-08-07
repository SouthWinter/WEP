"""CLI for compact feature-only evidence routing."""

from __future__ import annotations

import argparse

from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions
from recap.qwdc_witness_feature_router import parse_router_specs
from recap.qwdc_witness_route import extract_feature_rows_from_scores, parse_ints
from recap.qwdc_witness_router_selection import run_validation_selected_router, write_validation_selected_router_tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract compact QWDC features and run evidence portfolio routing.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    extract = sub.add_parser("extract")
    extract.add_argument("--scores", required=True)
    extract.add_argument("--features", required=True)
    extract.add_argument("--layers", default="")
    extract.add_argument("--contradiction-weight", type=float, default=1.0)

    analyze = sub.add_parser("analyze")
    _add_router_args(analyze)

    run = sub.add_parser("run")
    run.add_argument("--scores", required=True)
    run.add_argument("--features", required=True)
    run.add_argument("--contradiction-weight", type=float, default=1.0)
    run.add_argument("--layers", default="")
    _add_router_args(run, include_features=False)

    args = parser.parse_args()
    if args.cmd == "extract":
        print(
            extract_feature_rows_from_scores(
                args.scores,
                args.features,
                layers=parse_ints(args.layers),
                contradiction_weight=args.contradiction_weight,
            )
        )
        return
    if args.cmd == "run":
        extract_report = extract_feature_rows_from_scores(
            args.scores,
            args.features,
            layers=parse_ints(args.layers),
            contradiction_weight=args.contradiction_weight,
        )
        report = _run_router(args)
        report["extract"] = extract_report
        print(_summary(args, report))
        return
    report = _run_router(args)
    print(_summary(args, report))


def _add_router_args(parser: argparse.ArgumentParser, *, include_features: bool = True) -> None:
    if include_features:
        parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tables-dir", default="")
    parser.add_argument("--router-specs", default="")
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="error_average_precision")
    parser.add_argument("--config-selection-method", choices=["qwdc", "fused"], default="qwdc")
    parser.add_argument("--router-selection-method", choices=["qwdc", "fused"], default="fused")
    parser.add_argument("--include-confidence-fallback", action="store_true")
    parser.add_argument("--min-router-gain", type=float, default=0.05)
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--high-confidence-fractions", default="0.1,0.2,0.3,0.5,0.7,1.0")
    parser.add_argument("--min-bucket-train", type=int, default=100)
    parser.add_argument("--min-bucket-gain", type=float, default=0.0)
    parser.add_argument("--max-bucket-train-metric", type=float, default=0.995)
    parser.add_argument("--max-bucket-train-auroc", type=float, default=0.995)


def _run_router(args: argparse.Namespace) -> dict:
    report = run_validation_selected_router(
        features_path=args.features,
        output_path=args.output,
        router_specs=parse_router_specs(args.router_specs),
        betas=parse_betas(args.betas),
        folds=args.folds,
        inner_folds=args.inner_folds,
        seed=args.seed,
        selection_metric=args.selection_metric,
        config_selection_method=args.config_selection_method,
        router_selection_method=args.router_selection_method,
        include_confidence_fallback=args.include_confidence_fallback,
        min_router_gain=args.min_router_gain,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        high_confidence_fractions=parse_fractions(
            args.high_confidence_fractions,
            default=(0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
        ),
        min_bucket_train=args.min_bucket_train,
        min_bucket_gain=args.min_bucket_gain,
        max_bucket_train_metric=args.max_bucket_train_metric,
        max_bucket_train_auroc=args.max_bucket_train_auroc,
    )
    if args.tables_dir:
        report["tables"] = write_validation_selected_router_tables(args.output, args.tables_dir)
    return report


def _summary(args: argparse.Namespace, report: dict) -> dict:
    methods = {
        row["name"]: row
        for row in report.get("selected_router", {}).get("methods", [])
    }
    confidence = methods.get("confidence", {})
    fused = methods.get("fused", {})
    return {
        "features": args.features,
        "output": args.output,
        "tables_dir": args.tables_dir,
        "num_samples": report.get("num_samples", 0),
        "confidence_ap": confidence.get("error_average_precision"),
        "fused_ap": fused.get("error_average_precision"),
        "ap_delta": (
            float(fused["error_average_precision"]) - float(confidence["error_average_precision"])
            if confidence and fused
            else None
        ),
    }


if __name__ == "__main__":
    main()
