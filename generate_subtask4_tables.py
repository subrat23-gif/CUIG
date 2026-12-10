
#!/usr/bin/env python3

import json
import csv
import re
from pathlib import Path

ROOT = Path("/home/dse_413/cu ig_outputs/ThresholdAwareMerging".replace(" ", ""))
OUT = ROOT / "Reports" / "Subtask4"
OUT.mkdir(parents=True, exist_ok=True)

METRIC_ALIASES = {
    "UA": ["ua", "unlearning_accuracy", "unlearn_accuracy"],
    "RA_I": ["ra_i", "rai", "retain_accuracy_i", "retention_accuracy_i"],
    "RA_C": ["ra_c", "rac", "retain_accuracy_c", "retention_accuracy_c"],
}

def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten(v, key))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out

def identify(path):
    parts = path.parts
    domain = next(
        (p.lower() for p in parts if p.lower() in ("style", "object")),
        ""
    )
    variant = next(
        (p for p in parts if p in (
            "OriginalTIES", "TIESAwareAdaptiveTIES_v2"
        )),
        ""
    )
    thru = next(
        (p for p in parts if p.lower().startswith("thru")),
        ""
    )
    return domain, thru, variant

def metric_name(field):
    key = norm(field)
    for metric, aliases in METRIC_ALIASES.items():
        if any(norm(alias) in key for alias in aliases):
            return metric
    return None

def save_csv(path, rows):
    if not rows:
        print(f"No rows found for {path.name}")
        return
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}: {len(rows)} rows")

rows = []
schema = []

# Search only likely evaluation/result files, not model checkpoints.
for path in ROOT.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in (".json", ".csv"):
        continue

    name = path.name.lower()
    if not any(x in name for x in (
        "eval", "evaluation", "metric", "result", "performance"
    )):
        continue

    domain, thru, variant = identify(path)
    if not domain or not thru:
        continue

    try:
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            records = [flatten(data)]
        else:
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                records = [
                    {k: v for k, v in row.items()}
                    for row in csv.DictReader(f)
                ]
    except Exception as e:
        print(f"Skipped {path}: {e}")
        continue

    for record in records:
        output = {
            "domain": domain,
            "thru": thru,
            "variant": variant,
            "evaluation_file": str(path),
        }

        found = False
        for field, value in record.items():
            metric = metric_name(field)
            if metric:
                output[metric] = value
                output[f"{metric}_source_field"] = field
                found = True

            schema.append({
                "file": str(path),
                "field": field,
                "value": value,
            })

        if found:
            # Keep other fields useful for identifying evaluation split/step.
            for field, value in record.items():
                if metric_name(field) is None:
                    output[f"other__{field}"] = value
            rows.append(output)

save_csv(OUT / "subtask4_continual_evaluation.csv", rows)
save_csv(OUT / "subtask4_evaluation_schema.csv", schema)

print("\n========== SUBTASK 4 SUMMARY ==========")
print("Evaluation rows extracted:", len(rows))
print("Rows containing UA:", sum("UA" in r for r in rows))
print("Rows containing RA-I:", sum("RA_I" in r for r in rows))
print("Rows containing RA-C:", sum("RA_C" in r for r in rows))
print("Output:", OUT)
