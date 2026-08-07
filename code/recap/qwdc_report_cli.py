"""CLI for building QWDC/Witness Layer report artifacts."""

from __future__ import annotations

import argparse

from recap.qwdc_report import build_qwdc_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paper-style tables and plots for QWDC/Witness Layer runs.")
    parser.add_argument("--layer-sweep", required=True)
    parser.add_argument("--selective-report", required=True)
    parser.add_argument("--fusion-report", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-n-layers", type=int, default=10)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    report = build_qwdc_report(
        layer_sweep_path=args.layer_sweep,
        selective_report_path=args.selective_report,
        fusion_report_path=args.fusion_report,
        output_dir=args.output_dir,
        top_n_layers=args.top_n_layers,
        make_plots=not args.no_plots,
    )
    print(report)


if __name__ == "__main__":
    main()
