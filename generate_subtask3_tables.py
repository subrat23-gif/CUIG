
#!/usr/bin/env python3

import json
import csv
from pathlib import Path
from collections import defaultdict

ROOT = Path(
    "/home/dse_413/cuig_outputs/ThresholdAwareMerging"
)

OUTPUT_DIR = ROOT / "Reports" / "Subtask3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VARIANTS = {
    "OriginalTIES": "original",
    "TIESAwareAdaptiveTIES_v2": "adaptive",
}


def flatten(data, prefix=""):
    """Flatten nested JSON into dot-separated scalar fields."""
    result = {}

    if isinstance(data, dict):
        for key, value in data.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            result.update(flatten(value, name))

    elif isinstance(data, list):
        for i, value in enumerate(data):
            name = f"{prefix}[{i}]"
            result.update(flatten(value, name))

    else:
        result[prefix] = data

    return result


def identify_metadata(path):
    parts = path.parts

    domain = next(
        (p.lower() for p in parts if p.lower() in ("style", "object")),
        None
    )

    variant = next(
        (v for v in VARIANTS if v in parts),
        None
    )

    thru = next(
        (p for p in parts if p.lower().startswith("thru")),
        None
    )

    if not all([domain, variant, thru]):
        return None

    return domain, thru, VARIANTS[variant]


def write_csv(path, rows):
    if not rows:
        print(f"No records to write: {path.name}")
        return

    columns = list(dict.fromkeys(
        key for row in rows for key in row.keys()
    ))

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path} ({len(rows)} rows)")


# ---------------------------------------------------------
# 1. Discover and read metadata
# ---------------------------------------------------------

metadata_records = []
schema_records = []
paired = defaultdict(dict)

files = list(ROOT.rglob("merge_metadata.json"))

for path in files:
    identity = identify_metadata(path)

    if identity is None:
        continue

    domain, thru, variant = identity

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Could not read {path}: {e}")
        continue

    flat = flatten(data)

    record = {
        "domain": domain,
        "thru": thru,
        "variant": variant,
        "metadata_path": str(path),
        **flat,
    }

    metadata_records.append(record)
    paired[(domain, thru)][variant] = record

    for field, value in flat.items():
        schema_records.append({
            "domain": domain,
            "thru": thru,
            "variant": variant,
            "field": field,
            "value_type": type(value).__name__,
            "value": (
                json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list))
                else value
            ),
            "metadata_path": str(path),
        })


# ---------------------------------------------------------
# 2. Original vs adaptive comparison
# ---------------------------------------------------------

comparison_rows = []

for (domain, thru), variants in sorted(paired.items()):

    original = variants.get("original")
    adaptive = variants.get("adaptive")

    row = {
        "domain": domain,
        "thru": thru,
        "original_found": original is not None,
        "adaptive_found": adaptive is not None,
    }

    if original:
        row["original_metadata_path"] = original["metadata_path"]

    if adaptive:
        row["adaptive_metadata_path"] = adaptive["metadata_path"]

    if original and adaptive:
        original_fields = {
            k: v for k, v in original.items()
            if k not in {
                "domain", "thru", "variant", "metadata_path"
            }
        }

        adaptive_fields = {
            k: v for k, v in adaptive.items()
            if k not in {
                "domain", "thru", "variant", "metadata_path"
            }
        }

        common_fields = set(original_fields) & set(adaptive_fields)

        for field in sorted(common_fields):
            ov = original_fields[field]
            av = adaptive_fields[field]

            row[f"original__{field}"] = ov
            row[f"adaptive__{field}"] = av

            # Calculate differences only for numeric values.
            if (
                isinstance(ov, (int, float))
                and not isinstance(ov, bool)
                and isinstance(av, (int, float))
                and not isinstance(av, bool)
            ):
                row[f"delta__{field}"] = av - ov

    comparison_rows.append(row)


# ---------------------------------------------------------
# 3. Save consolidated outputs
# ---------------------------------------------------------

write_csv(
    OUTPUT_DIR / "subtask3_metadata_long.csv",
    metadata_records
)

write_csv(
    OUTPUT_DIR / "subtask3_comparison.csv",
    comparison_rows
)

write_csv(
    OUTPUT_DIR / "subtask3_schema_inventory.csv",
    schema_records
)


# ---------------------------------------------------------
# 4. Print coverage summary
# ---------------------------------------------------------

print("\n========== SUBTASK 3 SUMMARY ==========")
print("Metadata files discovered:", len(files))
print("Metadata files successfully parsed:", len(metadata_records))
print("Comparison groups:", len(comparison_rows))

for domain in ("object", "style"):
    groups = [
        (key, value)
        for key, value in paired.items()
        if key[0] == domain
    ]

    both = sum(
        "original" in variants and "adaptive" in variants
        for _, variants in groups
    )

    print(
        f"{domain.title()}: {len(groups)} groups, "
        f"{both} with both variants"
    )

print("\nReports saved in:", OUTPUT_DIR)
