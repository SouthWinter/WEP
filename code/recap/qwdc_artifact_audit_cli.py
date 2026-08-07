"""CLI for QWDC artifact audits."""

from __future__ import annotations

import argparse

from recap.qwdc_artifact_audit import build_artifact_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit QWDC gains against simple artifact priors.")
    parser.add_argument("--features", required=True)
    parser.add_argument("--router-report", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--probes", default="")
    parser.add_argument("--route", default="selected_router", choices=["global", "selected_router"])
    parser.add_argument("--groups", default="")
    args = parser.parse_args()

    groups = [value.strip() for value in args.groups.split(",") if value.strip()] or None
    result = build_artifact_audit(
        features_path=args.features,
        router_report_path=args.router_report,
        output_dir=args.output_dir,
        probes_path=args.probes or None,
        route=args.route,
        groups=groups,
    )
    print(result)


if __name__ == "__main__":
    main()
