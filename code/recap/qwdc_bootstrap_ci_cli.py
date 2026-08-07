"""CLI for QWDC bootstrap confidence intervals."""

from __future__ import annotations

import argparse

from recap.qwdc_bootstrap_ci import build_bootstrap_ci_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build bootstrap confidence intervals for key QWDC methods.")
    parser.add_argument("--output-dir", default="runs/qwdc_bootstrap_ci")
    parser.add_argument("--num-bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(build_bootstrap_ci_report(output_dir=args.output_dir, num_bootstrap=args.num_bootstrap, seed=args.seed))


if __name__ == "__main__":
    main()
