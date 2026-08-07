"""CLI for QWDC localization baseline audits."""

from __future__ import annotations

import argparse

from recap.io import read_jsonl, write_json, write_jsonl
from recap.qwdc_localization_audit import audit_localization


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit QWDC localization against uniform and sink baselines.")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples-output", default="")
    args = parser.parse_args()
    report = audit_localization(read_jsonl(args.scores), read_jsonl(args.annotations))
    samples = report.pop("samples")
    if args.samples_output:
        write_jsonl(args.samples_output, samples)
    write_json(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
