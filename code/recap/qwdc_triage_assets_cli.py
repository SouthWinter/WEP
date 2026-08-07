"""CLI for generating paper-facing QWDC triage assets."""

from __future__ import annotations

import argparse

from recap.qwdc_triage_assets import build_triage_assets, default_triage_reports, parse_report_specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CSV/SVG assets for QWDC selective triage.")
    parser.add_argument("--triage-report", action="append", default=[], help="Dataset=path to a route_triage_report.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--group-dataset", default="AMBER-D")
    parser.add_argument("--group-features", default="")
    parser.add_argument("--group-route-report", default="")
    parser.add_argument("--group-probes", default="")
    parser.add_argument("--case-count", type=int, default=40)
    args = parser.parse_args()

    reports = parse_report_specs(args.triage_report) if args.triage_report else default_triage_reports()
    result = build_triage_assets(
        reports,
        output_dir=args.output_dir,
        group_dataset=args.group_dataset,
        group_features_path=args.group_features or None,
        group_route_report_path=args.group_route_report or None,
        group_probes_path=args.group_probes or None,
        case_count=args.case_count,
    )
    print(result)


if __name__ == "__main__":
    main()
