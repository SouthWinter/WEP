"""CLI for AP-first confidence/QWDC held-out fusion reports."""

from __future__ import annotations

import argparse

from recap.qwdc_confidence_fusion_report import parse_fusion_betas, write_confidence_qwdc_fusion_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an AP-first held-out confidence/QWDC fusion report.")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--betas", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-metric", default="ap", choices=["ap", "auroc"])
    args = parser.parse_args()
    report = write_confidence_qwdc_fusion_report(
        scores_path=args.scores,
        output_path=args.output,
        betas=parse_fusion_betas(args.betas),
        folds=args.folds,
        seed=args.seed,
        selection_metric=args.selection_metric,
    )
    print(report)


if __name__ == "__main__":
    main()
