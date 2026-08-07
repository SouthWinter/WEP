"""CLI for paper-grade QWDC main-result tables."""

from __future__ import annotations

import argparse

from recap.qwdc_paper_main_results import build_paper_main_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paper-grade QWDC main-result tables.")
    parser.add_argument("--output-dir", default="runs/qwdc_paper_main_results")
    parser.add_argument("--num-bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ci-roles", default="core")
    parser.add_argument("--ci-metrics", default="ap,auroc,p10")
    args = parser.parse_args()
    print(
        build_paper_main_results(
            output_dir=args.output_dir,
            num_bootstrap=args.num_bootstrap,
            seed=args.seed,
            ci_roles=tuple(value.strip() for value in args.ci_roles.split(",") if value.strip()),
            ci_metrics=tuple(value.strip() for value in args.ci_metrics.split(",") if value.strip()),
        )
    )


if __name__ == "__main__":
    main()
