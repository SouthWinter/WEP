"""CLI for type-conditioned QWDC evidence portfolios."""

from __future__ import annotations

import argparse

from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions
from recap.qwdc_type_conditioned_portfolio import run_type_conditioned_portfolio, write_type_conditioned_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run type-conditioned QWDC evidence portfolios.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run")
    run.add_argument("--features", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--slice-field", default="group")
    run.add_argument("--betas", default="")
    run.add_argument("--folds", type=int, default=5)
    run.add_argument("--inner-folds", type=int, default=5)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--selection-metric", default="error_average_precision")
    run.add_argument("--min-slice-train", type=int, default=40)
    run.add_argument("--min-slice-val", type=int, default=10)
    run.add_argument("--min-slice-val-errors", type=int, default=2)
    run.add_argument("--min-val-gain", type=float, default=0.0)
    run.add_argument("--score-calibration", default="slice_z", choices=["none", "slice_z"])
    run.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    run.add_argument("--include-scores", action="store_true")

    summary = sub.add_parser("summary")
    summary.add_argument("--report", action="append", required=True, help="NAME=PATH. Can be repeated.")
    summary.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.cmd == "run":
        report = run_type_conditioned_portfolio(
            features_path=args.features,
            output_path=args.output,
            slice_field=args.slice_field,
            betas=parse_betas(args.betas),
            folds=args.folds,
            inner_folds=args.inner_folds,
            seed=args.seed,
            selection_metric=args.selection_metric,
            min_slice_train=args.min_slice_train,
            min_slice_val=args.min_slice_val,
            min_slice_val_errors=args.min_slice_val_errors,
            min_val_gain=args.min_val_gain,
            score_calibration=args.score_calibration,
            review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
            include_scores=args.include_scores,
        )
        methods = {row["name"]: row for row in report.get("methods", [])}
        confidence = methods.get("confidence", {})
        typed = methods.get("type_conditioned", {})
        print(
            {
                "features": args.features,
                "output": args.output,
                "num_samples": report.get("num_samples", 0),
                "confidence_ap": confidence.get("error_average_precision", 0.0),
                "type_ap": typed.get("error_average_precision", 0.0),
                "type_ap_delta": typed.get("delta_vs_confidence", {}).get("error_average_precision", 0.0),
                "type_auroc_delta": typed.get("delta_vs_confidence", {}).get("error_auroc", 0.0),
                "method_counts": report.get("method_counts", []),
            }
        )
        return

    reports = []
    for item in args.report:
        if "=" not in item:
            raise ValueError(f"--report must use NAME=PATH form, got {item!r}")
        name, path = item.split("=", 1)
        reports.append((name, path))
    print(write_type_conditioned_summary(reports, args.output))


if __name__ == "__main__":
    main()
