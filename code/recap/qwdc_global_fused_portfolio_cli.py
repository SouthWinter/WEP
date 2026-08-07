"""CLI for held-out global fused evidence portfolio."""

from __future__ import annotations

import argparse

from recap.qwdc_fusion import parse_betas
from recap.qwdc_global_fused_portfolio import (
    run_portfolio_ablation,
    run_global_fused_portfolio,
    run_stability_gated_portfolio,
    run_stability_gated_portfolio_bootstrap,
    write_global_fused_portfolio_summary,
    write_portfolio_ablation_summary,
)
from recap.qwdc_selective import parse_fractions
from recap.qwdc_portfolio_sanity import run_stability_gated_portfolio_sanity, write_sanity_markdown
from recap.qwdc_review_budget import write_review_budget_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run global evidence portfolio selected by fused risk.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run")
    _add_common_run_args(run)

    gated = sub.add_parser("gated")
    _add_common_run_args(gated)
    gated.add_argument("--stability-min-top-share", type=float, default=0.8)

    bootstrap = sub.add_parser("bootstrap")
    _add_common_run_args(bootstrap)
    bootstrap.add_argument("--stability-min-top-share", type=float, default=0.8)
    bootstrap.add_argument("--num-bootstrap", type=int, default=500)
    bootstrap.add_argument("--metrics", default="ap,auroc")

    summary = sub.add_parser("summary")
    summary.add_argument("--report", action="append", required=True, help="NAME=PATH. Can be repeated.")
    summary.add_argument("--output", required=True)

    sanity = sub.add_parser("sanity")
    _add_common_run_args(sanity)
    sanity.add_argument("--stability-min-top-share", type=float, default=0.8)
    sanity.add_argument("--repeats", type=int, default=50)
    sanity.add_argument("--modes", default="evidence_shuffle,label_shuffle,confidence_shuffle")
    sanity.add_argument(
        "--reselect-null-routes",
        action="store_true",
        help="Reselect evidence routes inside each shuffled null trial. Slower; default fixes the real held-out routes.",
    )

    sanity_summary = sub.add_parser("sanity-summary")
    sanity_summary.add_argument("--report", action="append", required=True, help="NAME=PATH. Can be repeated.")
    sanity_summary.add_argument("--output", required=True)

    ablation = sub.add_parser("ablation")
    _add_common_run_args(ablation)
    ablation.add_argument("--stability-min-top-share", type=float, default=0.8)

    ablation_summary = sub.add_parser("ablation-summary")
    ablation_summary.add_argument("--report", action="append", required=True, help="NAME=PATH. Can be repeated.")
    ablation_summary.add_argument("--output", required=True)

    review_budget = sub.add_parser("review-budget")
    review_budget.add_argument("--report", action="append", required=True, help="NAME=PATH. Can be repeated.")
    review_budget.add_argument("--output", required=True)
    review_budget.add_argument("--final-methods", default="stability_gated_fused,fused")

    args = parser.parse_args()
    if args.cmd in {"run", "gated"}:
        runner = run_global_fused_portfolio if args.cmd == "run" else run_stability_gated_portfolio
        kwargs = {
            "features_path": args.features,
            "output_path": args.output,
            "betas": parse_betas(args.betas),
            "folds": args.folds,
            "seed": args.seed,
            "selection_metric": args.selection_metric,
            "review_budgets": parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        }
        if args.cmd == "gated":
            kwargs["stability_min_top_share"] = args.stability_min_top_share
        report = runner(**kwargs)
        methods = {row["name"]: row for row in report["methods"]}
        print(
            {
                "features": args.features,
                "output": args.output,
                "num_samples": report["num_samples"],
                "portfolio": report.get("portfolio", ""),
                "selected_portfolio": report.get("stability_gate", {}).get("selected_portfolio", report.get("portfolio", "")),
                "confidence_ap": methods["confidence"]["error_average_precision"],
                "fused_ap": methods["fused"]["error_average_precision"],
                "ap_delta": report["fusion_minus_confidence"]["error_average_precision"],
            }
        )
        return

    if args.cmd == "bootstrap":
        report = run_stability_gated_portfolio_bootstrap(
            features_path=args.features,
            output_path=args.output,
            betas=parse_betas(args.betas),
            folds=args.folds,
            seed=args.seed,
            selection_metric=args.selection_metric,
            review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
            stability_min_top_share=args.stability_min_top_share,
            num_bootstrap=args.num_bootstrap,
            metrics=[item.strip() for item in str(args.metrics).split(",") if item.strip()],
        )
        metrics = {row["metric"]: row for row in report["metrics"]}
        print(
            {
                "features": args.features,
                "output": args.output,
                "num_samples": report["num_samples"],
                "selected_portfolio": report.get("stability_gate", {}).get("selected_portfolio", report.get("portfolio", "")),
                "ap_delta": metrics["ap"]["delta"],
                "ap_delta_ci95": metrics["ap"]["delta_ci95"],
                "auroc_delta": metrics["auroc"]["delta"],
                "auroc_delta_ci95": metrics["auroc"]["delta_ci95"],
            }
        )
        return

    if args.cmd == "sanity":
        report = run_stability_gated_portfolio_sanity(
            features_path=args.features,
            output_path=args.output,
            betas=parse_betas(args.betas),
            folds=args.folds,
            seed=args.seed,
            selection_metric=args.selection_metric,
            review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
            stability_min_top_share=args.stability_min_top_share,
            repeats=args.repeats,
            modes=[item.strip() for item in str(args.modes).split(",") if item.strip()],
            fixed_real_route=not args.reselect_null_routes,
        )
        print(
            {
                "features": args.features,
                "output": args.output,
                "num_samples": report["num_samples"],
                "real_ap_delta": report["real"]["ap_delta"],
                "sanity": [
                    {
                        "mode": row["mode"],
                        "null_ap_delta_mean": row["ap_delta"]["mean"],
                        "null_ap_delta_ci95": row["ap_delta"]["ci95"],
                        "p_ge_real": row["ap_delta"]["p_ge_real"],
                    }
                    for row in report["sanity"]
                ],
            }
        )
        return

    if args.cmd == "sanity-summary":
        reports = []
        for item in args.report:
            if "=" not in item:
                raise ValueError(f"--report must use NAME=PATH form, got {item!r}")
            name, path = item.split("=", 1)
            reports.append((name, path))
        print(write_sanity_markdown(reports, args.output))
        return

    if args.cmd == "ablation":
        report = run_portfolio_ablation(
            features_path=args.features,
            output_path=args.output,
            betas=parse_betas(args.betas),
            folds=args.folds,
            seed=args.seed,
            selection_metric=args.selection_metric,
            review_budgets=parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
            stability_min_top_share=args.stability_min_top_share,
        )
        methods = {row["name"]: row for row in report["methods"]}
        print(
            {
                "features": args.features,
                "output": args.output,
                "num_samples": report["num_samples"],
                "selected_portfolio": report.get("stability_gate", {}).get("selected_portfolio", ""),
                "confidence_ap": methods["confidence"]["error_average_precision"],
                "original_ap_delta": methods["original_qwdc_scalar"]["delta_vs_confidence"]["error_average_precision"],
                "qwdc_fused_ap_delta": methods["qwdc_selected_fused"]["delta_vs_confidence"]["error_average_precision"],
                "fused_selected_ap_delta": methods["fused_selected_fused"]["delta_vs_confidence"]["error_average_precision"],
                "final_ap_delta": methods["stability_gated_fused"]["delta_vs_confidence"]["error_average_precision"],
            }
        )
        return

    if args.cmd == "ablation-summary":
        reports = []
        for item in args.report:
            if "=" not in item:
                raise ValueError(f"--report must use NAME=PATH form, got {item!r}")
            name, path = item.split("=", 1)
            reports.append((name, path))
        print(write_portfolio_ablation_summary(reports, args.output))
        return

    if args.cmd == "review-budget":
        reports = []
        for item in args.report:
            if "=" not in item:
                raise ValueError(f"--report must use NAME=PATH form, got {item!r}")
            name, path = item.split("=", 1)
            reports.append((name, path))
        print(
            write_review_budget_report(
                reports,
                args.output,
                final_methods=[item.strip() for item in str(args.final_methods).split(",") if item.strip()],
            )
        )
        return

    reports = []
    for item in args.report:
        if "=" not in item:
            raise ValueError(f"--report must use NAME=PATH form, got {item!r}")
        name, path = item.split("=", 1)
        reports.append((name, path))
    print(write_global_fused_portfolio_summary(reports, args.output))


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="error_average_precision")
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")


if __name__ == "__main__":
    main()
