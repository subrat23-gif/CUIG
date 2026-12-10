
#!/usr/bin/env python3

"""
SUBTASK 2: Concept-specific threshold estimation report.

Reads:
  - ties_aware_threshold_result.json
  - thresholds.json

Validates:
  - Stored threshold against tested_points.
  - Target UA attainment.
  - Image counts.
  - Duplicate and missing records.

Generates:
  1. minimum_thresholds_long.csv
  2. object_threshold_matrix.csv
  3. style_threshold_matrix.csv
  4. threshold_validation.csv
  5. threshold_calibration_details.csv

No GPU required.
"""

import argparse
import csv
import json
import math
from pathlib import Path


RESULT_FILE = "ties_aware_threshold_result.json"
AGGREGATE_FILE = "thresholds.json"


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARNING] Could not read {path}: {e}")
        return None


def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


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


def same(a, b):
    if a is None or b is None:
        return False
    return math.isclose(float(a), float(b), abs_tol=1e-8)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="/home/dse_413/cuig_outputs/ThresholdAwareMerging/"
                "TIESAwareThresholdSweepsByTopK"
    )

    parser.add_argument(
        "--output",
        default=None
    )

    args = parser.parse_args()

    root = Path(args.root).resolve()

    output = (
        Path(args.output).resolve()
        if args.output
        else root.parent / "Reports" / "Subtask2"
    )

    output.mkdir(parents=True, exist_ok=True)

    print("\nSUBTASK 2: THRESHOLD ESTIMATION")
    print("Input :", root)
    print("Output:", output)

    result_files = sorted(root.rglob(RESULT_FILE))
    aggregate_files = sorted(root.rglob(AGGREGATE_FILE))

    print("Individual JSON files:", len(result_files))
    print("Aggregate JSON files :", len(aggregate_files))

    records = {}
    validation = []

    # ---------------------------------------------------
    # 1. Read individual concept result JSON files.
    # ---------------------------------------------------

    for path in result_files:

        data = load_json(path)

        if not isinstance(data, dict):
            continue

        domain = data.get("domain")
        concept = data.get("concept")
        top_k = number(data.get("top_k"))

        if not domain or not concept or top_k is None:
            validation.append({
                "domain": domain,
                "concept": concept,
                "top_k": top_k,
                "status": "INVALID_METADATA",
                "details": str(path)
            })
            continue

        key = (domain.lower(), concept, top_k)

        if key in records:
            validation.append({
                "domain": domain,
                "concept": concept,
                "top_k": top_k,
                "status": "DUPLICATE",
                "details": str(path)
            })
            continue

        target = number(data.get("target_ua"))
        stored_threshold = number(
            data.get("threshold_lambda",
                     data.get("threshold_alpha"))
        )

        points = data.get("tested_points", [])

        # ------------------------------------------------
        # 2. Find the smallest tested coefficient satisfying
        #    the target UA.
        # ------------------------------------------------

        successful_points = []

        for point in points:

            alpha = number(point.get("lambda"))
            ua = number(point.get("ua"))

            if (
                alpha is not None
                and ua is not None
                and target is not None
                and ua >= target
            ):
                successful_points.append((alpha, ua, point))

        calculated_threshold = (
            min(successful_points, key=lambda x: x[0])
            if successful_points
            else None
        )

        calculated_alpha = (
            calculated_threshold[0]
            if calculated_threshold
            else None
        )

        calculated_ua = (
            calculated_threshold[1]
            if calculated_threshold
            else None
        )

        reached = data.get("threshold_reached")

        # ------------------------------------------------
        # 3. Validate stored vs calculated threshold.
        # ------------------------------------------------

        if reached is True and calculated_alpha is None:
            status = "ERROR_NO_SUCCESSFUL_TEST_POINT"

        elif reached is False and calculated_alpha is not None:
            status = "ERROR_THRESHOLD_NOT_RECORDED"

        elif reached is False:
            status = "NOT_REACHED"

        elif same(stored_threshold, calculated_alpha):
            status = "VALID"

        else:
            status = "THRESHOLD_MISMATCH"

        threshold_point = None

        if calculated_threshold:
            threshold_point = calculated_threshold[2]

        expected_images = number(
            data.get("expected_images_per_point")
        )

        actual_images = (
            number(threshold_point.get("eval_count"))
            if threshold_point else None
        )

        if expected_images is not None and actual_images is not None:
            image_status = (
                "OK" if expected_images == actual_images
                else "IMAGE_COUNT_MISMATCH"
            )
        else:
            image_status = "UNKNOWN"

        records[key] = {
            "domain": domain,
            "concept": concept,
            "top_k": top_k,
            "stored_threshold": stored_threshold,
            "calculated_threshold": calculated_alpha,
            "threshold_ua": calculated_ua,
            "target_ua": target,
            "threshold_reached": reached,
            "status": status,
            "image_status": image_status,
            "actual_images": actual_images,
            "expected_images": expected_images,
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
            "seeds": json.dumps(data.get("seeds", [])),
            "result_file": str(path.relative_to(root)),
            "number_of_tested_points": len(points)
        }

        validation.append({
            "domain": domain,
            "concept": concept,
            "top_k": top_k,
            "status": status,
            "stored_threshold": stored_threshold,
            "calculated_threshold": calculated_alpha,
            "image_status": image_status,
            "details": str(path.relative_to(root))
        })

    # ---------------------------------------------------
    # 4. Use aggregate thresholds as fallback records.
    # ---------------------------------------------------

    for path in aggregate_files:

        data = load_json(path)

        if not isinstance(data, dict):
            continue

        domain = data.get("domain")
        thresholds = data.get("thresholds", {})

        if not domain or not isinstance(thresholds, dict):
            continue

        for concept, item in thresholds.items():

            top_k = number(item.get("top_k"))

            if top_k is None:
                continue

            key = (domain.lower(), concept, top_k)

            if key in records:
                continue

            records[key] = {
                "domain": domain,
                "concept": concept,
                "top_k": top_k,
                "stored_threshold": number(
                    item.get("threshold_alpha",
                             item.get("threshold_lambda"))
                ),
                "calculated_threshold": None,
                "threshold_ua": None,
                "target_ua": number(item.get("target_ua")),
                "threshold_reached": item.get("threshold_reached"),
                "status": "AGGREGATE_ONLY_NOT_INDEPENDENTLY_VERIFIED",
                "image_status": "UNKNOWN",
                "actual_images": None,
                "expected_images": None,
                "lambda_min": None,
                "lambda_max": None,
                "coarse_step": None,
                "refine_step": None,
                "seeds": None,
                "result_file": item.get("result_file"),
                "number_of_tested_points": None
            }

    # ---------------------------------------------------
    # 5. Create long-format threshold table.
    # ---------------------------------------------------

    rows = []

    for key, r in sorted(records.items()):

        rows.append({
            "domain": r["domain"],
            "concept": r["concept"],
            "top_k": r["top_k"],
            "minimum_threshold_alpha": (
                r["calculated_threshold"]
                if r["calculated_threshold"] is not None
                else r["stored_threshold"]
            ),
            "stored_threshold_alpha": r["stored_threshold"],
            "threshold_reached": r["threshold_reached"],
            "target_UA_percent": r["target_ua"],
            "UA_at_threshold_percent": r["threshold_ua"],
            "images_evaluated": r["actual_images"],
            "expected_images": r["expected_images"],
            "image_status": r["image_status"],
            "validation_status": r["status"],
            "coarse_step": r["coarse_step"],
            "refine_step": r["refine_step"],
            "seeds": r["seeds"],
            "source_file": r["result_file"]
        })

    # ---------------------------------------------------
    # 6. Create wide-format matrices.
    # ---------------------------------------------------

    def create_matrix(domain):

        subset = [
            r for r in rows
            if r["domain"].lower() == domain
        ]

        concepts = sorted(set(r["concept"] for r in subset))
        top_ks = sorted(set(r["top_k"] for r in subset))

        matrix = []

        for concept in concepts:

            row = {"concept": concept}

            for k in top_ks:

                match = next(
                    (
                        r for r in subset
                        if r["concept"] == concept
                        and r["top_k"] == k
                    ),
                    None
                )

                column = f"topk_{k:.2f}"

                if match:
                    row[column] = match["minimum_threshold_alpha"]
                else:
                    row[column] = None

            matrix.append(row)

        columns = ["concept"] + [
            f"topk_{k:.2f}" for k in top_ks
        ]

        return matrix, columns

    object_matrix, object_columns = create_matrix("object")
    style_matrix, style_columns = create_matrix("style")

    # ---------------------------------------------------
    # 7. Calibration configuration table.
    # ---------------------------------------------------

    calibration_rows = []

    for r in records.values():
        calibration_rows.append({
            "domain": r["domain"],
            "concept": r["concept"],
            "top_k": r["top_k"],
            "lambda_min": r["lambda_min"],
            "lambda_max": r["lambda_max"],
            "coarse_step": r["coarse_step"],
            "refine_step": r["refine_step"],
            "number_of_tested_points": r["number_of_tested_points"],
            "seeds": r["seeds"],
            "expected_images": r["expected_images"]
        })

    # ---------------------------------------------------
    # 8. Save all outputs.
    # ---------------------------------------------------

    write_csv(
        output / "minimum_thresholds_long.csv",
        rows,
        [
            "domain", "concept", "top_k",
            "minimum_threshold_alpha", "stored_threshold_alpha",
            "threshold_reached", "target_UA_percent",
            "UA_at_threshold_percent", "images_evaluated",
            "expected_images", "image_status",
            "validation_status", "coarse_step", "refine_step",
            "seeds", "source_file"
        ]
    )

    write_csv(
        output / "object_threshold_matrix.csv",
        object_matrix,
        object_columns
    )

    write_csv(
        output / "style_threshold_matrix.csv",
        style_matrix,
        style_columns
    )

    write_csv(
        output / "threshold_validation.csv",
        validation,
        [
            "domain", "concept", "top_k", "status",
            "stored_threshold", "calculated_threshold",
            "image_status", "details"
        ]
    )

    write_csv(
        output / "threshold_calibration_details.csv",
        calibration_rows,
        [
            "domain", "concept", "top_k",
            "lambda_min", "lambda_max",
            "coarse_step", "refine_step",
            "number_of_tested_points",
            "seeds", "expected_images"
        ]
    )

    # ---------------------------------------------------
    # 9. Final audit.
    # ---------------------------------------------------

    print("\n========== SUBTASK 2 AUDIT ==========")
    print("Total records:", len(records))

    for domain in ("object", "style"):

        subset = [
            r for r in records.values()
            if r["domain"].lower() == domain
        ]

        valid = sum(r["status"] == "VALID" for r in subset)
        reached = sum(r["threshold_reached"] is True for r in subset)

        print(
            f"{domain.upper()}: {len(subset)} records | "
            f"{reached} reached | {valid} independently validated"
        )

    issues = [
        r for r in validation
        if r["status"] not in ("VALID",)
        or r.get("image_status") not in ("OK", "UNKNOWN")
    ]

    print("Validation warnings/errors:", len(issues))
    print("Output directory:", output)


if __name__ == "__main__":
    main()
