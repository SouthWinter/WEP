"""CLI for budget-aware residual QWDC reranking."""

from __future__ import annotations

import argparse

from recap.qwdc_budget_residual import run_budget_residual
from recap.qwdc_selective import parse_fractions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run budget-aware residual reranking.")
    parser.add_argument("--route-report", required=True)
    parser.add_argument("--features", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gammas", default="0,0.1,0.25,0.5,1.0")
    parser.add_argument("--gate-fractions", default="0.01,0.02,0.05,0.1")
    parser.add_argument("--folds", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="top_1_precision")
    parser.add_argument("--min-train-ap-delta", type=float, default=-0.002)
    parser.add_argument("--min-train-metric-gain", type=float, default=0.0)
    parser.add_argument("--residual-group-field", default="")
    parser.add_argument("--min-group-train", type=int, default=100)
    parser.add_argument("--guard-slice-field", default="")
    parser.add_argument("--max-guard-slice-metric-loss", type=float, default=1.0)
    parser.add_argument("--guard-slice-loss-penalty", type=float, default=0.0)
    parser.add_argument("--min-guard-slice-train", type=int, default=100)
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    args = parser.parse_args()

    report = run_budget_residual(
        route_report_path=args.route_report,
        features_path=args.features or None,
        output_path=args.output,
        gammas=parse_fractions(args.gammas, default=(0.0, 0.1, 0.25, 0.5, 1.0)),
        gate_fractions=parse_fractions(args.gate_fractions, default=(0.01, 0.02, 0.05, 0.1)),
        folds=args.folds or None,
        seed=args.seed,
        selection_metric=args.selection_metric,
        min_train_ap_delta=args.min_train_ap_delta,
        min_train_metric_gain=args.min_train_metric_gain,
        residual_group_field=args.residual_group_field,
        min_group_train=args.min_group_train,
        guard_slice_field=args.guard_slice_field,
        max_guard_slice_metric_loss=args.max_guard_slice_metric_loss,
        guard_slice_loss_penalty=args.guard_slice_loss_penalty,
        min_guard_slice_train=args.min_guard_slice_train,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
    )
    print(
        {
            "output": args.output,
            "num_samples": report["num_samples"],
            "selection_metric": report["selection_metric"],
            "residual_group_field": report["residual_group_field"],
            "guard_slice_field": report["guard_slice_field"],
            "guard_slice_loss_penalty": report["guard_slice_loss_penalty"],
            "selection_counts": report["selection_counts"],
        }
    )


if __name__ == "__main__":
    main()
