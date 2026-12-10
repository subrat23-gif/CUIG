
#!/usr/bin/env python3
"""
Subtask 1: Aggregate TIES-aware threshold sweep results.

Reads:
  - ties_aware_threshold_result.json
  - ties_aware_threshold_sweep.csv
  - thresholds.json

Generates:
  1. coefficient_sweep_all.csv
  2. threshold_summary_all.csv
  3. threshold_matrix.csv
  4. data_quality_report.csv

No model or GPU execution is required.
"""

import argparse
import csv
import json
import math
from pathlib import Path


RESULT_NAME = "ties_aware_threshold_result.json"
SWEEP_NAME = "ties_aware_threshold_sweep.csv"


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        print(f"[WARNING] Cannot read {path}: {exc}")
        return None


def read_csv(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception as exc:
        print(f"[WARNING] Cannot read {path}: {exc}")
        return []


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=columns,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"[SAVED] {path} ({len(rows)} rows)")


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def relative_path(path, root):
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="/home/dse_413/cuig_outputs/ThresholdAwareMerging/"
                "TIESAwareThresholdSweepsByTopK",
        help="Root directory containing threshold sweep outputs"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output directory for consolidated tables"
    )

    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: {root}")

    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else root.parent / "Reports" / "Subtask1"
    )
    output.mkdir(parents=True, exist_ok=True)

    print(f"\nInput root : {root}")
    print(f"Output dir : {output}\n")

    # -------------------------------------------------------
    # 1. Read individual threshold result JSON files.
    # -------------------------------------------------------

    result_files = sorted(root.rglob(RESULT_NAME))

    print(f"Individual result JSON files found: {len(result_files)}")

    metadata = {}
    quality = []

    for path in result_files:
        data = read_json(path)

        if not isinstance(data, dict):
            continue

        domain = data.get("domain")
        concept = data.get("concept")
        top_k = to_float(data.get("top_k"))

        if not domain or not concept or top_k is None:
            quality.append({
                "file": relative_path(path, root),
                "issue": "Missing domain, concept, or top_k"
            })
            continue

        key = (domain.lower(), concept, top_k)

        if key in metadata:
            quality.append({
                "file": relative_path(path, root),
                "issue": "Duplicate result JSON for same domain/concept/top_k"
            })
            continue

        metadata[key] = {
            "domain": domain,
            "concept": concept,
            "top_k": top_k,
            "threshold": to_float(
                data.get("threshold_lambda",
                         data.get("threshold_alpha"))
            ),
            "threshold_reached": data.get("threshold_reached"),
            "target_ua": to_float(data.get("target_ua")),
            "lambda_min": (
                data.get("lambda_range", [None, None])[0]
                if data.get("lambda_range") else None
            ),
            "lambda_max": (
                data.get("lambda_range", [None, None])[1]
                if data.get("lambda_range") else None
            ),
            "coarse_step": data.get("coarse_step"),
            "refine_step": data.get("refine_step"),
            "expected_images": data.get("expected_images_per_point"),
            "seeds": json.dumps(data.get("seeds", [])),
            "result_file": relative_path(path, root),
            "tested_points": data.get("tested_points", [])
        }

    # -------------------------------------------------------
    # 2. Read aggregate thresholds.json files.
    #    These provide a fallback if individual JSON is absent.
    # -------------------------------------------------------

    aggregate_files = sorted(root.rglob("thresholds.json"))

    for path in aggregate_files:
        data = read_json(path)

        if not isinstance(data, dict):
            continue

        domain = data.get("domain")
        thresholds = data.get("thresholds", {})

        if not domain or not isinstance(thresholds, dict):
            continue

        for concept, item in thresholds.items():
            top_k = to_float(item.get("top_k"))

            if top_k is None:
                continue

            key = (domain.lower(), concept, top_k)

            if key not in metadata:
                metadata[key] = {
                    "domain": domain,
                    "concept": concept,
                    "top_k": top_k,
                    "threshold": to_float(
                        item.get("threshold_alpha",
                                 item.get("threshold_lambda"))
                    ),
                    "threshold_reached": item.get("threshold_reached"),
                    "target_ua": to_float(item.get("target_ua")),
                    "lambda_min": None,
                    "lambda_max": None,
                    "coarse_step": None,
                    "refine_step": None,
                    "expected_images": None,
                    "seeds": None,
                    "result_file": item.get("result_file"),
                    "tested_points": []
                }

    # -------------------------------------------------------
    # 3. Build coefficient-wise performance table.
    # -------------------------------------------------------

    sweep_rows = []
    matched_csv_keys = set()

    for key, info in metadata.items():

        domain = info["domain"]
        concept = info["concept"]
        top_k = info["top_k"]
        threshold = info["threshold"]

        # Locate the corresponding per-concept CSV.
        result_path = root / info["result_file"] \
            if info["result_file"] and not str(info["result_file"]).startswith("/") \
            else None

        # Prefer the actual JSON's sibling CSV.
        csv_path = None

        if result_path and result_path.exists():
            candidate = result_path.parent / SWEEP_NAME
            if candidate.exists():
                csv_path = candidate

        # Otherwise search by concept and top-k directory.
        if csv_path is None:
            topk_tag = f"topk_{top_k:.2f}".replace(".", "p")

            candidates = list(
                root.glob(
                    f"{topk_tag}/{info['domain'].capitalize()}/"
                    f"{concept}/{SWEEP_NAME}"
                )
            )

            if candidates:
                csv_path = candidates[0]

        points = []

        if csv_path and csv_path.exists():
            matched_csv_keys.add(key)
            raw_points = read_csv(csv_path)

            for p in raw_points:
                points.append({
                    "lambda": to_float(p.get("lambda")),
                    "accuracy": to_float(p.get("accuracy")),
                    "ua": to_float(p.get("ua")),
                    "eval_count": to_float(p.get("eval_count")),
                    "target_ua": to_float(p.get("target_ua"))
                })

        # If CSV is unavailable, use tested_points from JSON.
        if not points:
            points = info["tested_points"]

        if not points:
            quality.append({
                "file": info["result_file"],
                "issue": "No sweep CSV or tested_points available"
            })

        for p in points:
            alpha = to_float(p.get("lambda"))
            ua = to_float(p.get("ua"))
            accuracy = to_float(p.get("accuracy"))
            eval_count = to_float(p.get("eval_count"))

            expected = to_float(info["expected_images"])

            count_status = "unknown"
            if expected is not None and eval_count is not None:
                count_status = (
                    "OK" if eval_count == expected else "COUNT_MISMATCH"
                )

            sweep_rows.append({
                "domain": domain,
                "concept": concept,
                "top_k": top_k,
                "lambda": alpha,
                "accuracy_percent": accuracy,
                "UA_percent": ua,
                "target_UA_percent": (
                    to_float(p.get("target_ua"))
                    or info["target_ua"]
                ),
                "threshold_lambda": threshold,
                "is_threshold_point": (
                    alpha is not None and threshold is not None
                    and math.isclose(alpha, threshold, abs_tol=1e-8)
                ),
                "eval_count": eval_count,
                "expected_images": expected,
                "image_count_status": count_status,
                "source_file": info["result_file"]
            })

            if count_status == "COUNT_MISMATCH":
                quality.append({
                    "file": info["result_file"],
                    "issue": (
                        f"Image count mismatch at lambda={alpha}: "
                        f"{eval_count} vs expected {expected}"
                    )
                })

    # -------------------------------------------------------
    # 4. Build one-row-per-concept threshold summary.
    # -------------------------------------------------------

    summary_rows = []

    for key, info in sorted(metadata.items()):
        threshold = info["threshold"]

        threshold_point = None

        for row in sweep_rows:
            if (
                row["domain"].lower() == info["domain"].lower()
                and row["concept"] == info["concept"]
                and row["top_k"] == info["top_k"]
                and row["is_threshold_point"]
            ):
                threshold_point = row
                break

        reached = info["threshold_reached"]

        if threshold is not None and threshold_point is None:
            # The threshold may be present in aggregate JSON only.
            threshold_ua = None
            threshold_accuracy = None
            threshold_count = None
        elif threshold_point:
            threshold_ua = threshold_point["UA_percent"]
            threshold_accuracy = threshold_point["accuracy_percent"]
            threshold_count = threshold_point["eval_count"]
        else:
            threshold_ua = None
            threshold_accuracy = None
            threshold_count = None

        summary_rows.append({
            "domain": info["domain"],
            "concept": info["concept"],
            "top_k": info["top_k"],
            "threshold_lambda": threshold,
            "threshold_reached": reached,
            "target_UA_percent": info["target_ua"],
            "UA_at_threshold_percent": threshold_ua,
            "classifier_accuracy_at_threshold_percent": threshold_accuracy,
            "images_at_threshold": threshold_count,
            "expected_images_per_point": info["expected_images"],
            "coarse_step": info["coarse_step"],
            "refine_step": info["refine_step"],
            "seeds": info["seeds"],
            "source_file": info["result_file"]
        })

    # -------------------------------------------------------
    # 5. Save all tables.
    # -------------------------------------------------------

    sweep_columns = [
        "domain", "concept", "top_k", "lambda",
        "accuracy_percent", "UA_percent", "target_UA_percent",
        "threshold_lambda", "is_threshold_point",
        "eval_count", "expected_images", "image_count_status",
        "source_file"
    ]

    summary_columns = [
        "domain", "concept", "top_k", "threshold_lambda",
        "threshold_reached", "target_UA_percent",
        "UA_at_threshold_percent",
        "classifier_accuracy_at_threshold_percent",
        "images_at_threshold", "expected_images_per_point",
        "coarse_step", "refine_step", "seeds", "source_file"
    ]

    write_csv(
        output / "coefficient_sweep_all.csv",
        sweep_rows,
        sweep_columns
    )

    write_csv(
        output / "threshold_summary_all.csv",
        summary_rows,
        summary_columns
    )

    # Long-format threshold matrix: easy to pivot in Excel/LaTeX.
    write_csv(
        output / "threshold_matrix.csv",
        [
            {
                "domain": r["domain"],
                "concept": r["concept"],
                "top_k": r["top_k"],
                "threshold_lambda": r["threshold_lambda"],
                "threshold_reached": r["threshold_reached"]
            }
            for r in summary_rows
        ],
        [
            "domain", "concept", "top_k",
            "threshold_lambda", "threshold_reached"
        ]
    )

    write_csv(
        output / "data_quality_report.csv",
        quality,
        ["file", "issue"]
    )

    # -------------------------------------------------------
    # 6. Print a concise audit summary.
    # -------------------------------------------------------

    print("\n========== SUBTASK 1 REPORT ==========")
    print(f"Concept/top-k records : {len(metadata)}")
    print(f"Sweep observations    : {len(sweep_rows)}")
    print(f"Threshold summaries   : {len(summary_rows)}")
    print(f"Quality warnings      : {len(quality)}")

    for domain in sorted(set(r["domain"] for r in summary_rows)):
        subset = [r for r in summary_rows if r["domain"] == domain]
        reached = sum(r["threshold_reached"] is True for r in subset)
        print(
            f"{domain}: {len(subset)} records, "
            f"{reached} thresholds reached"
        )

    print(f"\nAll tables saved in:\n{output}")


if __name__ == "__main__":
    main()
