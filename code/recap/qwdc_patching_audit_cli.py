"""CLI for paired QWDC activation-patching statistics."""

from __future__ import annotations

import argparse

from recap.io import read_jsonl, write_json
from recap.qwdc_patching_audit import audit_patching


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit top-vs-random QWDC activation patching.")
    parser.add_argument("--records", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-repeats", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    report = audit_patching(
        read_jsonl(args.records), bootstrap_repeats=args.bootstrap_repeats, seed=args.seed
    )
    write_json(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
