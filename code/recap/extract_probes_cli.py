"""Extract compact probe JSONL files from scored records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from recap.io import write_jsonl


PROBE_KEYS = (
    "sample_id",
    "id",
    "dataset",
    "source_dataset",
    "probe",
    "rice_view",
    "image",
    "image_path",
    "image_root",
    "question",
    "target_answer",
    "answer",
    "relation",
    "base_relation",
    "source_caption",
    "image_id",
    "binary_polarity",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract compact probes from JSONL score records.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--probe-name", default="orig")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    rows = list(_iter_probes(args.input, probe_name=args.probe_name, limit=args.limit))
    if not rows:
        raise ValueError(f"No probes extracted from {args.input}")
    write_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} probes to {args.output}")


def _iter_probes(path: str, *, probe_name: str, limit: int | None):
    seen: set[tuple[str, str]] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if probe_name and str(row.get("probe", "")) != probe_name:
                continue
            probe = {key: row[key] for key in PROBE_KEYS if key in row and row[key] is not None}
            if not probe.get("question") or not (probe.get("target_answer") or probe.get("answer")):
                continue
            if not probe.get("probe"):
                probe["probe"] = "orig"
            key = (str(probe.get("sample_id", probe.get("id", ""))), str(probe.get("probe", "")))
            if key in seen:
                continue
            seen.add(key)
            yield probe
            if limit is not None and len(seen) >= int(limit):
                return


if __name__ == "__main__":
    main()
