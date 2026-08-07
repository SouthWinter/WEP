"""CLI for cross-dataset confidence/QWDC fusion transfer."""

from __future__ import annotations

import argparse

from recap.qwdc_cross_dataset_fusion_report import parse_fusion_betas, write_cross_dataset_fusion_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cross-dataset QWDC/confidence fusion transfer report.")
    parser.add_argument(
        "--score",
        action="append",
        required=True,
        help="Dataset score path in NAME=PATH form. Can be repeated.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--betas", default="")
    parser.add_argument("--selection-metric", default="ap", choices=["ap", "auroc"])
    args = parser.parse_args()
    score_paths = {}
    for item in args.score:
        if "=" not in item:
            raise ValueError(f"--score must use NAME=PATH form, got {item!r}")
        name, path = item.split("=", 1)
        score_paths[name] = path
    report = write_cross_dataset_fusion_report(
        score_paths=score_paths,
        output_path=args.output,
        betas=parse_fusion_betas(args.betas),
        selection_metric=args.selection_metric,
    )
    print(report)


if __name__ == "__main__":
    main()
