"""CLI for extracting QWDC qualitative case studies."""

from __future__ import annotations

import argparse

from recap.qwdc_case_studies import build_case_studies


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract qualitative case studies from QWDC feature files.")
    parser.add_argument("--features", action="append", required=True, help="NAME=PATH. Can be repeated.")
    parser.add_argument("--portfolio", action="append", default=[], help="NAME=PATH report with held-out routes. Can be repeated.")
    parser.add_argument("--metadata", action="append", required=True, help="JSONL metadata/probe/score file. Can be repeated.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-budget", type=float, default=0.10)
    parser.add_argument("--confidence-safe-threshold", type=float, default=0.50)
    parser.add_argument("--cases-per-report", type=int, default=5)
    args = parser.parse_args()

    reports = []
    for item in args.features:
        if "=" not in item:
            raise ValueError(f"--features must use NAME=PATH form, got {item!r}")
        name, path = item.split("=", 1)
        reports.append((name, path))
    result = build_case_studies(
        feature_reports=reports,
        metadata_paths=args.metadata,
        output_path=args.output,
        portfolio_reports=_name_paths(args.portfolio),
        seed=args.seed,
        top_budget=args.top_budget,
        confidence_safe_threshold=args.confidence_safe_threshold,
        cases_per_report=args.cases_per_report,
    )
    print({"summary": result["summary"], "json": result["json"], "groups": len(result["groups"])})


def _name_paths(items: list[str]) -> list[tuple[str, str]]:
    reports = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"item must use NAME=PATH form, got {item!r}")
        name, path = item.split("=", 1)
        reports.append((name, path))
    return reports


if __name__ == "__main__":
    main()
