#!/usr/bin/env python
"""Stream a QWDC score JSONL into a localization-only artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


KEEP = (
    "sample_id",
    "dataset",
    "image",
    "correct",
    "pred_answer",
    "target_answer",
    "qwdc_image_grid_thw",
    "qwdc_visual_projection",
    "qwdc_visual_map_bins",
    "qwdc_visual_token_count",
    "qwdc_original_visual_token_count",
    "qwdc_subject_witness",
    "qwdc_object_witness",
    "qwdc_sink_prior",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source, target = Path(args.input), Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with source.open(encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            if not line.strip():
                continue
            row = json.loads(line)
            compact = {key: row[key] for key in KEEP if key in row}
            writer.write(json.dumps(compact, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    print(f"Wrote {count} localization-only rows to {target}")


if __name__ == "__main__":
    main()
