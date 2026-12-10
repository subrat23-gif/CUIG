
#!/usr/bin/env python3

import csv
import json
from pathlib import Path

ROOT = Path("/home/dse_413/cuig_outputs/ThresholdAwareMerging")
REPORTS = ROOT / "Reports"
SUBTASK4_FILE = REPORTS / "Subtask4" / "subtask4_continual_evaluation.csv"
OUT = REPORTS / "Subtask5"
OUT.mkdir(parents=True, exist_ok=True)

VARIANTS = {
    "OriginalTIES": "original",
    "TIESAwareAdaptiveTIES_v2": "adaptive",
}

def flatten(data, prefix=""):
    result = {}
    if isinstance(data, dict):
        for key, value in data.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            result.update(flatten(value, name))
    elif isinstance(data, list):
        for i, value in enumerate(data):
            result.update(flatten(value, f"{prefix}[{i}]"))
    else:
        result[prefix] = data
    return result

def to_number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def write_csv(path, rows):
    if not rows:
        print(f"No rows to write: {path.name}")
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}: {len(rows)} rows")


# ---------------------------------------------------------
# 1. Extract parameter drift from merge metadata
# ---------------------------------------------------------

drift_by_key = {}
drift_rows = []

for path in ROOT.rglob("merge_metadata.json"):
    parts = path.parts

    domain = next(
        (p.lower() for p in parts if p.lower() in ("style", "object")),
        None
    )
    variant_name = next(
        (p for p in parts if p in VARIANTS),
        None
    )
    thru = next(
        (p for p in parts if p.lower().startswith("thru")),
        None
    )

    if not all([domain, variant_name, thru]):
        continue

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Skipped metadata {path}: {e}")
        continue

    flat = flatten(data)
    variant = VARIANTS[variant_name]

    drift = {
        "absolute_l2_drift": flat.get(
            "parameter_drift.absolute_l2_drift"
        ),
        "relative_l2_drift": flat.get(
            "parameter_drift.relative_l2_drift"
        ),
        "mean_absolute_parameter_drift": flat.get(
            "parameter_drift.mean_absolute_parameter_drift"
        ),
        "merged_parameter_count": flat.get(
            "parameter_drift.merged_parameter_count"
        ),
        "merged_tensor_count": flat.get(
            "parameter_drift.merged_tensor_count"
        ),
        "metadata_path": str(path),
    }

    key = (domain, thru, variant)
    drift_by_key[key] = drift

    drift_rows.append({
        "domain": domain,
        "thru": thru,
        "variant": variant,
        **drift,
    })


# ---------------------------------------------------------
# 2. Pair Original and Adaptive parameter drift
# ---------------------------------------------------------

groups = {}

for (domain, thru, variant), drift in drift_by_key.items():
    groups.setdefault((domain, thru), {})[variant] = drift

drift_comparison = []

DRIFT_FIELDS = [
    "absolute_l2_drift",
    "relative_l2_drift",
    "mean_absolute_parameter_drift",
]

for (domain, thru), variants in sorted(groups.items()):
    original = variants.get("original", {})
    adaptive = variants.get("adaptive", {})

    row = {
        "domain": domain,
        "thru": thru,
        "original_found": bool(original),
        "adaptive_found": bool(adaptive),
    }

    for field in DRIFT_FIELDS:
        ov = to_number(original.get(field))
        av = to_number(adaptive.get(field))

        row[f"original_{field}"] = ov
        row[f"adaptive_{field}"] = av
        row[f"adaptive_minus_original_{field}"] = (
            av - ov if ov is not None and av is not None else None
        )

    row["original_metadata_path"] = original.get("metadata_path")
    row["adaptive_metadata_path"] = adaptive.get("metadata_path")
    drift_comparison.append(row)


# ---------------------------------------------------------
# 3. Load Subtask 4 performance metrics
# ---------------------------------------------------------

performance_groups = {}

if SUBTASK4_FILE.exists():
    with SUBTASK4_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        for record in csv.DictReader(f):
            key = (
                record.get("domain", ""),
                record.get("thru", ""),
            )
            variant = record.get("variant", "")

            if variant not in ("original", "adaptive"):
                continue

            performance_groups.setdefault(key, {})[variant] = record
else:
    print(
        "WARNING: Subtask 4 CSV not found. "
        "Performance comparison will be empty."
    )


# ---------------------------------------------------------
# 4. Combine performance and drift
# ---------------------------------------------------------

performance_comparison = []

for key, variants in sorted(performance_groups.items()):
    domain, thru = key
    original = variants.get("original", {})
    adaptive = variants.get("adaptive", {})

    row = {
        "domain": domain,
        "thru": thru,
        "original_found": bool(original),
        "adaptive_found": bool(adaptive),
    }

    for metric in ("UA", "RA_I", "RA_C"):
        ov = to_number(original.get(metric))
        av = to_number(adaptive.get(metric))

        row[f"original_{metric}"] = ov
        row[f"adaptive_{metric}"] = av
        row[f"adaptive_minus_original_{metric}"] = (
            av - ov if ov is not None and av is not None else None
        )

    drift = drift_by_key.get((domain, thru, "original"), {})
    adaptive_drift = drift_by_key.get((domain, thru, "adaptive"), {})

    for field in DRIFT_FIELDS:
        ov = to_number(drift.get(field))
        av = to_number(adaptive_drift.get(field))

        row[f"original_{field}"] = ov
        row[f"adaptive_{field}"] = av
        row[f"adaptive_minus_original_{field}"] = (
            av - ov if ov is not None and av is not None else None
        )

    row["original_evaluation_file"] = original.get("evaluation_file")
    row["adaptive_evaluation_file"] = adaptive.get("evaluation_file")

    performance_comparison.append(row)


# ---------------------------------------------------------
# 5. Save reports
# ---------------------------------------------------------

write_csv(
    OUT / "subtask5_parameter_drift_long.csv",
    drift_rows
)

write_csv(
    OUT / "subtask5_parameter_drift_comparison.csv",
    drift_comparison
)

write_csv(
    OUT / "subtask5_performance_and_drift_comparison.csv",
    performance_comparison
)

print("\n========== SUBTASK 5 SUMMARY ==========")
print("Parameter drift records:", len(drift_rows))
print("Drift comparison groups:", len(drift_comparison))
print("Performance comparison groups:", len(performance_comparison))
print("Output:", OUT)
