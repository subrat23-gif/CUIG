#!/usr/bin/env python3
"""Build and evaluate full 12-concept Style TIES vs top-k-matched TAAM.

This uses the repository's exact TIES implementation and the endpoint-specific
lambda/top-k values from BashScripts/Independent/Style/Merge/TIES/ConAbl.sh.
For each endpoint, every task vector's adaptive lambda is read from a calibration
performed at that endpoint's top-k. This avoids applying a top-k=0.20 threshold
inside a merge that uses top-k=0.40/0.60/0.80.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from diffusers import UNet2DConditionModel

STYLES = [
    "Abstractionism", "Byzantine", "Cartoon", "Cold_Warm", "Ukiyoe",
    "Van_Gogh", "Neon_Lines", "Picasso", "On_Fire", "Magic_Cube",
    "Winter", "Vibrant_Flow",
]
RETAIN_STYLES = [
    "Blossom_Season", "Rust", "Crayon", "Fauvism", "Superstring",
    "Red_Blue_Ink", "Gorgeous_Love", "French", "Joy", "Greenfield",
    "Expressionism", "Impressionism",
]
RETAIN_OBJECTS = [
    "Architectures", "Butterfly", "Flame", "Flowers", "Horses", "Human",
    "Sea", "Trees",
]
KEY_FILTER = ["attn2.to_k", "attn2.to_v"]

# Copied exactly from BashScripts/Independent/Style/Merge/TIES/ConAbl.sh.
BASELINE_LAMBDA = {
    "Byzantine": 1.25, "Cartoon": 1.25, "Cold_Warm": 1.75,
    "Ukiyoe": 1.75, "Van_Gogh": 1.75, "Neon_Lines": 2.25,
    "Picasso": 2.25, "On_Fire": 2.25, "Magic_Cube": 2.25,
    "Winter": 2.75, "Vibrant_Flow": 2.75,
}
BASELINE_TOPK = {
    "Byzantine": 0.80, "Cartoon": 0.40, "Cold_Warm": 0.80,
    "Ukiyoe": 0.40, "Van_Gogh": 0.40, "Neon_Lines": 0.40,
    "Picasso": 0.80, "On_Fire": 0.60, "Magic_Cube": 0.40,
    "Winter": 0.40, "Vibrant_Flow": 0.40,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", default="/home/dse_413/CUIG")
    p.add_argument("--python", default="/home/dse_413/.conda/envs/cuig_paper/bin/python")
    p.add_argument("--independent-root", default="/home/dse_413/cuig_outputs/Independent")
    p.add_argument("--threshold-root", default="/home/dse_413/cuig_outputs/ThresholdAwareMerging/TIESAwareThresholdSweepsByTopK")
    p.add_argument("--output-root", default="/home/dse_413/cuig_outputs/ThresholdAwareMerging/Style/TIESAwareFullV2")
    p.add_argument("--baseline-root", default="/home/dse_413/cuig_outputs/ThresholdAwareMerging/Style/OriginalTIES")
    p.add_argument("--base-model-dir", default=None)
    p.add_argument("--classifier-dir", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--force-evaluate", action="store_true")
    return p.parse_args()


def json_array(items: list[str]) -> str:
    return json.dumps(items, separators=(",", ":"))


def load_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "unet" in obj:
        obj = obj["unet"]
    if not isinstance(obj, dict):
        raise TypeError(f"Expected state dict in {path}")
    state = {
        k: v.detach().cpu().float().contiguous()
        for k, v in obj.items()
        if isinstance(v, torch.Tensor) and any(token in k for token in KEY_FILTER)
    }
    if not state:
        raise ValueError(f"No cross-attention K/V weights found in {path}")
    return state


def compute_drift(base: dict[str, torch.Tensor], merged: dict[str, torch.Tensor]) -> dict[str, Any]:
    sum_sq = sum_abs = base_sq = 0.0
    n_params = n_tensors = 0
    for key, value in merged.items():
        if key not in base:
            raise KeyError(f"Merged key not found in base UNet: {key}")
        diff = value.detach().cpu().float() - base[key].detach().cpu().float()
        base_value = base[key].detach().cpu().float()
        sum_sq += float(torch.sum(diff * diff).item())
        sum_abs += float(torch.sum(diff.abs()).item())
        base_sq += float(torch.sum(base_value * base_value).item())
        n_params += diff.numel()
        n_tensors += 1
    l2 = sum_sq ** 0.5
    base_l2 = base_sq ** 0.5
    return {
        "merged_tensor_count": n_tensors,
        "merged_parameter_count": n_params,
        "absolute_l2_drift": l2,
        "relative_l2_drift": l2 / base_l2 if base_l2 else None,
        "mean_absolute_parameter_drift": sum_abs / n_params if n_params else None,
        "definition": "Cross-attention attn2.to_k and attn2.to_v only: ||W_merged-W_base||2 normalized by ||W_base||2.",
    }


def count_jpg(directory: Path) -> int:
    return len(list(directory.glob("*.jpg"))) if directory.exists() else 0


def run(command: list[str], cwd: Path) -> None:
    print("\nRUN:", " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), check=True)


def threshold_for(threshold_root: Path, concept: str, top_k: float) -> float:
    tag = f"{top_k:.2f}".replace(".", "p")
    file = threshold_root / f"topk_{tag}" / "Style" / "thresholds.json"
    if not file.is_file():
        raise FileNotFoundError(f"Missing top-k calibration manifest: {file}")
    payload = json.loads(file.read_text())
    if payload.get("domain") != "style":
        raise ValueError(f"Wrong domain in {file}: {payload.get('domain')}")
    entry = payload.get("thresholds", {}).get(concept)
    if not entry:
        raise KeyError(f"{concept} absent from {file}")
    if not entry.get("threshold_reached") or entry.get("threshold_alpha") is None:
        raise RuntimeError(f"No successful calibrated threshold for {concept} at top_k={top_k}: {entry}")
    if abs(float(entry.get("top_k", -1)) - top_k) > 1e-9:
        raise ValueError(f"Calibration top_k mismatch for {concept}: {entry.get('top_k')} vs {top_k}")
    if float(entry.get("target_ua", -1)) < 99.0:
        raise ValueError(f"Threshold target below 99% for {concept}: {entry.get('target_ua')}")
    return float(entry["threshold_alpha"])


def baseline_cache_is_valid(path: Path, endpoint: str, top_k: float, lam: float, expected: int) -> bool:
    images = path / "images"
    metrics = path / "metrics" / "summary.json"
    metadata_file = path / "merge_metadata.json"
    if count_jpg(images) != expected or not metrics.is_file() or not metadata_file.is_file():
        return False
    try:
        meta = json.loads(metadata_file.read_text())
        if meta.get("variant") not in ("OriginalTIES", None):
            return False
        if abs(float(meta.get("top_k", -1)) - top_k) > 1e-9:
            return False
        lambdas = meta.get("lambda_by_concept", {})
        if lambdas:
            if any(abs(float(v) - lam) > 1e-9 for v in lambdas.values()):
                return False
        else:
            stored_lambda = meta.get("baseline_global_lambda", meta.get("baseline_lambda", -1))
            if abs(float(stored_lambda) - lam) > 1e-9:
                return False
        if meta.get("endpoint") not in (None, endpoint):
            return False
        return True
    except Exception:
        return False


def main() -> None:
    args = parse_args()
    repo = Path(args.repo_root).resolve()
    base_dir = Path(args.base_model_dir or repo / "Checkpoints/Generators/UnlearnCanvas").resolve()
    classifier_dir = Path(args.classifier_dir or repo / "Checkpoints/Classifiers/UnlearnCanvas").resolve()
    independent_models = Path(args.independent_root).resolve() / "Style/Base/ConAbl/Models"
    threshold_root = Path(args.threshold_root).resolve()
    output_root = Path(args.output_root).resolve()
    baseline_root = Path(args.baseline_root).resolve()
    eval_dir = repo / "Evaluation/UnlearnCanvas"
    merge_dir = repo / "Regularizers/Merge"

    if not (base_dir / "model_index.json").is_file():
        raise FileNotFoundError(f"Missing local generator: {base_dir}")
    if not (classifier_dir / "object_classifier.pth").is_file() or not (classifier_dir / "style_classifier.pth").is_file():
        raise FileNotFoundError(f"Missing local evaluation classifiers: {classifier_dir}")
    evaluate_source = (eval_dir / "evaluate.py").read_text()
    if "pretrained=False" not in evaluate_source:
        raise RuntimeError("Patch evaluate.py to use timm.create_model(..., pretrained=False); local classifier checkpoints provide the trained weights.")
    if "os.path.basename(img_path)" not in evaluate_source:
        raise RuntimeError("The evaluate.py filename parsing fix is missing. Apply the basename fix before continuing.")

    missing = [str(independent_models / c / "delta.bin") for c in STYLES if not (independent_models / c / "delta.bin").is_file()]
    if missing:
        raise FileNotFoundError("Missing independent style checkpoints:\n" + "\n".join(missing))

    # Every endpoint's thresholds are calibrated at that endpoint's exact released top-k.
    threshold_values: dict[tuple[str, float], float] = {}
    for top_k in sorted(set(BASELINE_TOPK.values())):
        for concept in STYLES:
            threshold_values[(concept, top_k)] = threshold_for(threshold_root, concept, top_k)
    print("All 12 x top-k-specific style thresholds verified.", flush=True)

    sys.path.insert(0, str(merge_dir))
    from src.ties import ties_merge

    print(f"Loading base UNet on CPU from {base_dir}", flush=True)
    base_unet = UNet2DConditionModel.from_pretrained(
        str(base_dir), subfolder="unet", torch_dtype=torch.float32
    )
    base_state = {k: v.detach().cpu().float().contiguous() for k, v in base_unet.state_dict().items()}
    del base_unet

    task_states: dict[str, dict[str, torch.Tensor]] = {}
    reference_keys: set[str] | None = None
    for concept in STYLES:
        path = independent_models / concept / "delta.bin"
        state = load_checkpoint(path)
        keys = set(state)
        if reference_keys is None:
            reference_keys = keys
        elif keys != reference_keys:
            raise ValueError(f"K/V checkpoint key mismatch for {concept}: missing={sorted(reference_keys-keys)[:5]}, extra={sorted(keys-reference_keys)[:5]}")
        for key, value in state.items():
            if key not in base_state or value.shape != base_state[key].shape:
                raise ValueError(f"Checkpoint tensor mismatch for {concept}: {key}")
        task_states[concept] = state
        print(f"Loaded {concept}: {len(state)} K/V tensors", flush=True)

    comparison_rows: list[dict[str, Any]] = []
    cumulative: list[str] = []
    for endpoint in STYLES:
        cumulative.append(endpoint)
        if endpoint not in BASELINE_LAMBDA:
            print(f"Skipping thru{endpoint}: no released TIES endpoint hyperparameters (first one-concept prefix).", flush=True)
            continue

        baseline_lambda = BASELINE_LAMBDA[endpoint]
        top_k = BASELINE_TOPK[endpoint]
        adaptive_lambdas = [threshold_values[(concept, top_k)] for concept in cumulative]
        expected_images = 5 * len(RETAIN_OBJECTS) * (len(cumulative) + len(RETAIN_STYLES))
        unlearn_json = json_array(cumulative)
        retain_json = json_array(RETAIN_STYLES)
        cross_json = json_array(RETAIN_OBJECTS)
        objects_subset = json_array(RETAIN_OBJECTS)
        styles_subset = json_array(cumulative + RETAIN_STYLES)

        print("\n" + "=" * 88, flush=True)
        print(f"ENDPOINT thru{endpoint}: concepts={cumulative}", flush=True)
        print(f"Released Original TIES: lambda={baseline_lambda}, top_k={top_k}", flush=True)
        print("Adaptive coefficients:", dict(zip(cumulative, adaptive_lambdas)), flush=True)

        variants = {
            "OriginalTIES": [baseline_lambda] * len(cumulative),
            "TIESAwareAdaptiveTIES_v2": adaptive_lambdas,
        }
        endpoint_result: dict[str, Any] = {
            "endpoint": endpoint,
            "concepts": list(cumulative),
            "top_k": top_k,
            "original_ties_lambda": baseline_lambda,
            "adaptive_lambdas": dict(zip(cumulative, adaptive_lambdas)),
            "expected_images_per_method": expected_images,
            "metrics": {},
            "parameter_drift": {},
        }

        for variant, lambdas in variants.items():
            model_dir = output_root / variant / f"thru{endpoint}"
            model_dir.mkdir(parents=True, exist_ok=True)
            merged_path = model_dir / "merged_unet.pth"
            print(f"Building merge: {variant}", flush=True)
            merged_full = ties_merge(
                base_state_dict=base_state,
                ckpt_state_dicts=[task_states[c] for c in cumulative],
                key_filter=KEY_FILTER,
                lambda_val=lambdas,
                top_k=top_k,
                merge_func="mean",
            )
            merged_kv = {
                k: v.detach().cpu().float().contiguous()
                for k, v in merged_full.items()
                if any(token in k for token in KEY_FILTER)
            }
            if not merged_kv:
                raise RuntimeError(f"Empty merged K/V state for {variant} thru{endpoint}")
            torch.save(merged_kv, merged_path)
            drift = compute_drift(base_state, merged_kv)
            meta = {
                "domain": "style", "endpoint": endpoint, "concepts": list(cumulative),
                "variant": variant, "lambda_by_concept": dict(zip(cumulative, lambdas)),
                "baseline_global_lambda": baseline_lambda, "top_k": top_k,
                "merge_method": "official repository TIES", "merge_func": "mean",
                "key_filter": KEY_FILTER, "threshold_root": str(threshold_root),
                "source_checkpoints": {c: str(independent_models / c / "delta.bin") for c in cumulative},
                "parameter_drift": drift, "checkpoint": str(merged_path),
            }
            (model_dir / "merge_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
            endpoint_result["parameter_drift"][variant] = drift

            if variant == "OriginalTIES":
                cache_dir = baseline_root / f"thru{endpoint}"
                if baseline_cache_is_valid(cache_dir, endpoint, top_k, baseline_lambda, expected_images):
                    result_dir = cache_dir
                    print(f"Reusing verified Original TIES images/metrics: {result_dir}", flush=True)
                else:
                    result_dir = model_dir
                    print(f"Original TIES cache not verified; generating matched baseline at {result_dir}", flush=True)
            else:
                result_dir = model_dir

            image_dir = result_dir / "images"
            metrics_dir = result_dir / "metrics"
            metrics_dir.mkdir(parents=True, exist_ok=True)
            n_images = count_jpg(image_dir)
            if n_images < expected_images:
                run([
                    args.python, str(eval_dir / "sample.py"),
                    "--unet_ckpt_path", str(merged_path),
                    "--output_dir", str(image_dir),
                    "--objects_subset", objects_subset,
                    "--styles_subset", styles_subset,
                    "--pipeline_dir", str(base_dir),
                    "--seed", "188", "288", "588", "688", "888",
                ], cwd=eval_dir)
            n_images = count_jpg(image_dir)
            if n_images != expected_images:
                raise RuntimeError(f"{variant} thru{endpoint}: expected {expected_images} jpgs, found {n_images} in {image_dir}")

            summary_file = metrics_dir / "summary.json"
            if args.force_evaluate and summary_file.exists():
                summary_file.unlink()
            if not summary_file.is_file():
                run([
                    args.python, str(eval_dir / "evaluate.py"),
                    "--input_dir", str(image_dir),
                    "--output_dir", str(metrics_dir),
                    "--eval_classifier_dir", str(classifier_dir),
                    "--unlearn", unlearn_json,
                    "--retain", retain_json,
                    "--cross_retain", cross_json,
                ], cwd=eval_dir)
            if not summary_file.is_file():
                raise RuntimeError(f"Evaluation did not create {summary_file}")
            summary = json.loads(summary_file.read_text())
            endpoint_result["metrics"][variant] = summary
            endpoint_result.setdefault("result_directories", {})[variant] = str(result_dir)
            print(
                f"{variant}: UA={summary.get('UA')} IRA={summary.get('IRA')} CRA={summary.get('CRA')} ",
                flush=True,
            )

        result_path = output_root / f"thru{endpoint}_comparison.json"
        result_path.write_text(json.dumps(endpoint_result, indent=2) + "\n")
        comparison_rows.append(endpoint_result)
        (output_root / "full_style_comparison.json").write_text(
            json.dumps({"domain": "style", "completed_endpoints": [r["endpoint"] for r in comparison_rows], "results": comparison_rows}, indent=2) + "\n"
        )
        print(f"Saved endpoint comparison: {result_path}", flush=True)

    print("\nFULL STYLE TIES-AWARE COMPARISON COMPLETED", flush=True)
    print(f"Results: {output_root / 'full_style_comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
