#!/usr/bin/env python
"""Create a deterministic, order-independent probe subset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--probe-name", default="orig")
    args = parser.parse_args()

    rows = []
    with Path(args.input).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            row = json.loads(line)
            if args.probe_name and str(row.get("probe", "")) != args.probe_name:
                continue
            sample_id = str(row.get("sample_id", index))
            digest = hashlib.sha256(f"{args.seed}:{sample_id}".encode()).digest()
            rows.append((digest, index, row))
    rows.sort(key=lambda item: (item[0], item[1]))
    selected = rows[: max(0, int(args.limit))]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for _digest, _index, row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(selected)} deterministic probes to {output}")


if __name__ == "__main__":
    main()
