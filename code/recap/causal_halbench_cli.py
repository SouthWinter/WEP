"""CLI for converting Causal-HalBench into QWDC yes/no probes."""

from __future__ import annotations

import argparse
import os

from recap.causal_halbench import (
    convert_causal_halbench_to_probes,
    load_causal_halbench_hf_rows,
    read_causal_halbench_rows,
)
from recap.io import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Causal-HalBench into QWDC yes/no probes.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Local Causal-HalBench JSON/JSONL file or directory.")
    source.add_argument("--from-hf", action="store_true", help="Load from Hugging Face datasets.")
    parser.add_argument("--dataset-path", default="MM-Hallu/Causal-HalBench")
    parser.add_argument("--split", default="train")
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-root", default="")
    parser.add_argument("--image-output-dir", default="")
    parser.add_argument("--probe-name", default="orig")
    parser.add_argument("--dataset-name", default="Causal-HalBench")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tags", default="", help="Optional comma-separated tag filter, e.g. origin,inpainted.")
    parser.add_argument("--types", default="", help="Optional comma-separated type filter, e.g. target,absent.")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if args.from_hf:
        rows = load_causal_halbench_hf_rows(
            dataset_path=args.dataset_path,
            split=args.split,
            cache_dir=args.cache_dir or None,
            streaming=args.streaming,
            local_files_only=args.local_files_only,
            limit=args.limit,
        )
    else:
        rows = read_causal_halbench_rows(args.input)
    probes = convert_causal_halbench_to_probes(
        rows,
        image_root=args.image_root or None,
        image_output_dir=args.image_output_dir or None,
        probe_name=args.probe_name,
        dataset_name=args.dataset_name,
        limit=args.limit,
        tags=_split_set(args.tags),
        types=_split_set(args.types),
    )
    if not probes:
        raise ValueError("No Causal-HalBench probes were produced. Check filters, answers, and images.")
    write_jsonl(args.output, probes)
    print(f"Wrote {len(probes)} Causal-HalBench probes to {args.output}")


def _split_set(text: str) -> set[str]:
    return {value.strip() for value in str(text or "").split(",") if value.strip()}


if __name__ == "__main__":
    main()
