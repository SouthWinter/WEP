"""CLI for converting POPE annotations into QWDC yes/no probes."""

from __future__ import annotations

import argparse

from recap.io import write_jsonl
from recap.pope import convert_pope_to_probes, read_pope_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert POPE annotations into QWDC yes/no probes.")
    parser.add_argument("--input", required=True, help="POPE json/jsonl file or directory.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-root", default="")
    parser.add_argument("--probe-name", default="orig")
    parser.add_argument("--dataset-name", default="POPE")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--limit-per-split", type=int, default=None)
    args = parser.parse_args()

    rows = read_pope_rows(args.input)
    probes = convert_pope_to_probes(
        rows,
        image_root=args.image_root or None,
        probe_name=args.probe_name,
        dataset_name=args.dataset_name,
        limit=args.limit,
        limit_per_split=args.limit_per_split,
    )
    if not probes:
        raise ValueError("No POPE probes were produced. Check --input, answer labels, and image fields.")
    write_jsonl(args.output, probes)
    print(f"Wrote {len(probes)} POPE probes to {args.output}")


if __name__ == "__main__":
    main()
