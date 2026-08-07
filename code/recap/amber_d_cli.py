"""CLI for AMBER-D probe conversion."""

from __future__ import annotations

import argparse

from recap.amber_d import convert_amber_d_to_probes, read_amber_rows
from recap.io import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert AMBER-D annotations into QWDC yes/no probes.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-root", default="")
    parser.add_argument("--probe-name", default="orig")
    parser.add_argument("--dataset-name", default="AMBER-D")
    parser.add_argument("--annotations", default="", help="Optional official AMBER annotations.json for query-only files.")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    rows = read_amber_rows(args.input)
    annotation_rows = read_amber_rows(args.annotations) if args.annotations else None
    probes = convert_amber_d_to_probes(
        rows,
        annotation_rows=annotation_rows,
        image_root=args.image_root or None,
        probe_name=args.probe_name,
        dataset_name=args.dataset_name,
        limit=args.limit,
    )
    if not probes:
        raise ValueError("No AMBER-D probes were produced. For official AMBER query_discriminative*.json files, pass --annotations data/annotations.json.")
    write_jsonl(args.output, probes)
    print(f"Wrote {len(probes)} AMBER-D probes to {args.output}")


if __name__ == "__main__":
    main()
