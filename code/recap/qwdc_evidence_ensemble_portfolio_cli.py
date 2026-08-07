"""CLI for top-k QWDC evidence-ensemble portfolios."""

from __future__ import annotations

import argparse

from recap.qwdc_evidence_ensemble_portfolio import (
    run_evidence_ensemble_portfolio,
    run_evidence_ensemble_portfolio_bootstrap,
    write_evidence_ensemble_bootstrap_summary,
    write_evidence_ensemble_summary,
)
from recap.qwdc_evidence_ensemble_sanity import run_evidence_ensemble_portfolio_sanity, write_sanity_markdown
from recap.qwdc_fusion import parse_betas
from recap.qwdc_selective import parse_fractions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run top-k QWDC evidence-ensemble portfolios.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run")
    run.add_argument("--features", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--top-k", type=int, default=0, help="Fixed top-k; 0 uses --top-k-rule.")
    run.add_argument("--top-k-rule", default="sqrt", choices=["sqrt", "log2", "select"])
    run.add_argument("--top-k-candidates", default="1,2,3,5,8,13,21,36")
    run.add_argument("--betas", default="")
    run.add_argument("--folds", type=int, default=5)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--selection-metric", default="error_average_precision")
    run.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    run.add_argument("--fold-key", default="sample_id")
    run.add_argument("--include-scores", action="store_true")

    summary = sub.add_parser("summary")
    summary.add_argument("--report", action="append", required=True, help="NAME=PATH. Can be repeated.")
    summary.add_argument("--output", required=True)

    bootstrap = sub.add_parser("bootstrap")
    _add_common_run_args(bootstrap)
    bootstrap.add_argument("--num-bootstrap", type=int, default=500)
    bootstrap.add_argument("--metrics", default="ap,auroc")

    bootstrap_summary = sub.add_parser("bootstrap-summary")
    bootstrap_summary.add_argument("--report", action="append", required=True, help="NAME=PATH. Can be repeated.")
    bootstrap_summary.add_argument("--output", required=True)

    sanity = sub.add_parser("sanity")
    _add_common_run_args(sanity)
    sanity.add_argument("--repeats", type=int, default=50)
    sanity.add_argument("--modes", default="evidence_shuffle,label_shuffle,confidence_shuffle")
    sanity.add_argument(
        "--reselect-null-routes",
        action="store_true",
        help="Reselect ensemble routes inside each shuffled null trial. Slower; default fixes the real held-out routes.",
    )

    sanity_summary = sub.add_parser("sanity-summary")
    sanity_summary.add_argument("--report", action="append", required=True, help="NAME=PATH. Can be repeated.")
    sanity_summary.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.cmd == "run":
        report = run_evidence_ensemble_portfolio(
            features_path=args.features,
            output_path=args.output,
            **_common_run_kwargs(args),
            include_scores=args.include_scores,
        )
        methods = {row["name"]: row for row in report.get("methods", [])}
        confidence = methods.get("confidence", {})
        fused = methods.get("ensemble_fused", {})
        print(
            {
                "features": args.features,
                "output": args.output,
                "num_samples": report.get("num_samples", 0),
                "top_k": report.get("top_k", 0),
                "confidence_ap": confidence.get("error_average_precision", 0.0),
                "fused_ap": fused.get("error_average_precision", 0.0),
                "ap_delta": fused.get("delta_vs_confidence", {}).get("error_average_precision", 0.0),
                "auroc_delta": fused.get("delta_vs_confidence", {}).get("error_auroc", 0.0),
            }
        )
        return

    if args.cmd == "bootstrap":
        report = run_evidence_ensemble_portfolio_bootstrap(
            features_path=args.features,
            output_path=args.output,
            **_common_run_kwargs(args),
            num_bootstrap=args.num_bootstrap,
            metrics=[item.strip() for item in str(args.metrics).split(",") if item.strip()],
        )
        metrics = {row["metric"]: row for row in report.get("metrics", [])}
        ap = metrics.get("ap", {})
        auroc = metrics.get("auroc", {})
        print(
            {
                "features": args.features,
                "output": args.output,
                "num_samples": report.get("num_samples", 0),
                "ap_delta": ap.get("delta", 0.0),
                "ap_delta_ci95": ap.get("delta_ci95", [0.0, 0.0]),
                "auroc_delta": auroc.get("delta", 0.0),
                "auroc_delta_ci95": auroc.get("delta_ci95", [0.0, 0.0]),
            }
        )
        return

    if args.cmd == "bootstrap-summary":
        reports = []
        for item in args.report:
            if "=" not in item:
                raise ValueError(f"--report must use NAME=PATH form, got {item!r}")
            name, path = item.split("=", 1)
            reports.append((name, path))
        print(write_evidence_ensemble_bootstrap_summary(reports, args.output))
        return

    if args.cmd == "sanity":
        report = run_evidence_ensemble_portfolio_sanity(
            features_path=args.features,
            output_path=args.output,
            **_common_run_kwargs(args),
            repeats=args.repeats,
            modes=[item.strip() for item in str(args.modes).split(",") if item.strip()],
            fixed_real_route=not args.reselect_null_routes,
        )
        print(
            {
                "features": args.features,
                "output": args.output,
                "num_samples": report.get("num_samples", 0),
                "real_ap_delta": report.get("real", {}).get("ap_delta", 0.0),
                "sanity": [
                    {
                        "mode": row["mode"],
                        "null_ap_delta_mean": row["ap_delta"]["mean"],
                        "null_ap_delta_ci95": row["ap_delta"]["ci95"],
                        "p_ge_real": row["ap_delta"]["p_ge_real"],
                    }
                    for row in report.get("sanity", [])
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

    reports = []
    for item in args.report:
        if "=" not in item:
            raise ValueError(f"--report must use NAME=PATH form, got {item!r}")
        name, path = item.split("=", 1)
        reports.append((name, path))
    print(write_evidence_ensemble_summary(reports, args.output))


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=0, help="Fixed top-k; 0 uses --top-k-rule.")
    parser.add_argument("--top-k-rule", default="sqrt", choices=["sqrt", "log2", "select"])
    parser.add_argument("--top-k-candidates", default="1,2,3,5,8,13,21,36")
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="error_average_precision")
    parser.add_argument("--review-budgets", default="0.01,0.05,0.1,0.2,0.3")
    parser.add_argument("--fold-key", default="sample_id")


def _common_run_kwargs(args: argparse.Namespace) -> dict:
    return {
        "top_k": args.top_k if args.top_k > 0 else None,
        "top_k_rule": args.top_k_rule,
        "top_k_candidates": [int(value.strip()) for value in args.top_k_candidates.split(",") if value.strip()],
        "betas": parse_betas(args.betas),
        "folds": args.folds,
        "seed": args.seed,
        "selection_metric": args.selection_metric,
        "review_budgets": parse_fractions(args.review_budgets, default=(0.01, 0.05, 0.1, 0.2, 0.3)),
        "fold_key": args.fold_key,
    }


if __name__ == "__main__":
    main()
