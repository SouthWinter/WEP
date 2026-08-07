"""CLI for deployable dual-risk QWDC routing."""

from __future__ import annotations

import argparse

from recap.qwdc_dual_risk_router import run_dual_risk_router
from recap.qwdc_selective import parse_fractions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deployable dual-risk QWDC router.")
    parser.add_argument("--route-report", required=True)
    parser.add_argument("--features", default="")
    parser.add_argument("--score-cache", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gammas", default="0,0.1,0.25,0.5,1.0")
    parser.add_argument("--gate-fractions", default="0.01,0.02,0.05,0.1")
    parser.add_argument("--pred-answers", default="all,yes,no")
    parser.add_argument("--confidence-fractions", default="1.0,0.5,0.3")
    parser.add_argument("--residual-fractions", default="1.0")
    parser.add_argument("--folds", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="top_1_precision")
    parser.add_argument("--min-train-ap-delta", type=float, default=-0.002)
    parser.add_argument("--min-train-metric-gain", type=float, default=0.0)
    parser.add_argument("--min-omission-metric-gain", type=float, default=0.0)
    parser.add_argument("--max-fabrication-metric-loss", type=float, default=0.0)
    parser.add_argument("--fabrication-loss-penalty", type=float, default=1.0)
    parser.add_argument("--overall-gain-weight", type=float, default=0.25)
    parser.add_argument("--min-risk-slice-train", type=int, default=100)
    parser.add_argument("--min-condition-train", type=int, default=20)
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    args = parser.parse_args()

    report = run_dual_risk_router(
        route_report_path=args.route_report,
        features_path=args.features or None,
        score_cache_path=args.score_cache or None,
        output_path=args.output,
        gammas=parse_fractions(args.gammas, default=(0.0, 0.1, 0.25, 0.5, 1.0)),
        gate_fractions=parse_fractions(args.gate_fractions, default=(0.01, 0.02, 0.05, 0.1)),
        pred_answers=[value.strip() for value in args.pred_answers.split(",") if value.strip()],
        confidence_fractions=parse_fractions(args.confidence_fractions, default=(1.0, 0.5, 0.3)),
        residual_fractions=parse_fractions(args.residual_fractions, default=(1.0,)),
        folds=args.folds or None,
        seed=args.seed,
        selection_metric=args.selection_metric,
        min_train_ap_delta=args.min_train_ap_delta,
        min_train_metric_gain=args.min_train_metric_gain,
        min_omission_metric_gain=args.min_omission_metric_gain,
        max_fabrication_metric_loss=args.max_fabrication_metric_loss,
        fabrication_loss_penalty=args.fabrication_loss_penalty,
        overall_gain_weight=args.overall_gain_weight,
        min_risk_slice_train=args.min_risk_slice_train,
        min_condition_train=args.min_condition_train,
        review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
    )
    print(
        {
            "output": args.output,
            "num_samples": report["num_samples"],
            "selection_metric": report["selection_metric"],
            "selection_counts": report["selection_counts"],
        }
    )


if __name__ == "__main__":
    main()
