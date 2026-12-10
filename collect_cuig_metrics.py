#!/usr/bin/env python3
"""Collect CUIG summary.json files into one CSV without changing source results."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/home/dse_413/cuig_outputs", help="CUIG output root")
    parser.add_argument("--out", default="/home/dse_413/cuig_outputs/reproduction_metrics.csv")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    output = Path(args.out).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Output root does not exist: {root}")

    rows = []
    for path in sorted(root.rglob("summary.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"Skipping unreadable {path}: {exc}")
            continue
        if not isinstance(data, dict):
            continue
        rows.append({
            "experiment_path": str(path.parent.relative_to(root)),
            "UA": data.get("UA", data.get("unlearn_accuracy_avg", "")),
            "IRA": data.get("IRA", ""),
            "CRA": data.get("CRA", ""),
            "summary_json": str(path),
            "unlearn_detail": json.dumps(data.get("unlearn", {}), ensure_ascii=False),
            "retain_detail": json.dumps(data.get("retain", {}), ensure_ascii=False),
            "cross_retain_detail": json.dumps(data.get("cross_retain", {}), ensure_ascii=False),
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["experiment_path", "UA", "IRA", "CRA", "summary_json", "unlearn_detail", "retain_detail", "cross_retain_detail"]
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Collected {len(rows)} summary files")
    print(f"CSV: {output}")


if __name__ == "__main__":
    main()
