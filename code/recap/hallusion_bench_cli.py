"""CLI for converting HallusionBench into QWDC yes/no probes."""

from __future__ import annotations

import argparse
import os

from recap.hallusion_bench import convert_hallusion_to_probes, load_hallusion_hf_rows, read_hallusion_rows
from recap.io import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert HallusionBench into QWDC yes/no probes.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Local HallusionBench JSON/JSONL file or directory.")
    source.add_argument("--from-hf", action="store_true", help="Load from Hugging Face datasets.")
    parser.add_argument("--dataset-path", default="lmms-lab/HallusionBench")
    parser.add_argument("--split", default="image")
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-root", default="")
    parser.add_argument("--image-output-dir", default="")
    parser.add_argument("--probe-name", default="orig")
    parser.add_argument("--dataset-name", default="HallusionBench")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-no-visual", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if args.from_hf:
        rows = load_hallusion_hf_rows(
            dataset_path=args.dataset_path,
            split=args.split,
            cache_dir=args.cache_dir or None,
            streaming=args.streaming,
            local_files_only=args.local_files_only,
            limit=args.limit,
        )
    else:
        rows = read_hallusion_rows(args.input)
    probes = convert_hallusion_to_probes(
        rows,
        image_root=args.image_root or None,
        image_output_dir=args.image_output_dir or None,
        probe_name=args.probe_name,
        dataset_name=args.dataset_name,
        limit=args.limit,
        include_no_visual=args.include_no_visual,
    )
    if not probes:
        raise ValueError("No HallusionBench probes were produced. Check answers, images, and --include-no-visual.")
    write_jsonl(args.output, probes)
    print(f"Wrote {len(probes)} HallusionBench probes to {args.output}")


if __name__ == "__main__":
    main()
