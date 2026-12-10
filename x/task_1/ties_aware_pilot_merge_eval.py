#!/usr/bin/env python3
"""Two-concept (Bears + Birds) pilot: Original TIES vs TIES-aware adaptive TIES."""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from diffusers import UNet2DConditionModel

KEY_FILTER = ["attn2.to_k", "attn2.to_v"]
CONCEPTS = ["Bears", "Birds"]
RETAIN_OBJECTS = ["Architectures", "Butterfly", "Flame", "Flowers", "Horses", "Human", "Sea", "Trees"]
RETAIN_STYLES = ["Blossom_Season", "Rust", "Crayon", "Fauvism", "Superstring", "Red_Blue_Ink", "Gorgeous_Love", "French", "Joy", "Greenfield", "Expressionism", "Impressionism"]


def args_parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", default="/home/dse_413/CUIG")
    p.add_argument("--python", default="/home/dse_413/.conda/envs/cuig_paper/bin/python")
    p.add_argument("--base-model-dir", default=None)
    p.add_argument("--classifier-dir", default=None)
    p.add_argument("--independent-root", default="/home/dse_413/cuig_outputs/Independent")
    p.add_argument("--threshold-file", default="/home/dse_413/cuig_outputs/ThresholdAwareMerging/TIESAwareThresholdSweeps/Object/thresholds.json")
    p.add_argument("--output-root", default="/home/dse_413/cuig_outputs/ThresholdAwareMerging/TIESAwarePilot/Object")
    p.add_argument("--baseline-reuse-dir", default="/home/dse_413/cuig_outputs/ThresholdAwareMerging/Object/OriginalTIES/thruBirds")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def load_state(path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "unet" in obj:
        obj = obj["unet"]
    if not isinstance(obj, dict):
        raise ValueError(f"Expected state dict: {path}")
    return {k: v.detach().cpu().float().contiguous() for k, v in obj.items() if isinstance(v, torch.Tensor)}


def drift(base: dict[str, torch.Tensor], merged: dict[str, torch.Tensor]) -> dict[str, Any]:
    ss = sa = bs = 0.0
    n = tensors = 0
    for k, v in merged.items():
        if k not in base:
            continue
        d = v.float() - base[k].float()
        b = base[k].float()
        ss += float((d * d).sum().item())
        sa += float(d.abs().sum().item())
        bs += float((b * b).sum().item())
        n += d.numel()
        tensors += 1
    l2 = ss ** 0.5
    bl2 = bs ** 0.5
    return {
        "merged_tensor_count": tensors,
        "merged_parameter_count": n,
        "absolute_l2_drift": l2,
        "relative_l2_drift": l2 / bl2 if bl2 else None,
        "mean_absolute_parameter_drift": sa / n if n else None,
        "definition": "KV cross-attention only: ||W_merged-W_base||2 and normalized by ||W_base||2",
    }


def count_jpg(p: Path) -> int:
    return len(list(p.glob("*.jpg"))) if p.exists() else 0


def run(cmd: list[str]) -> None:
    print("RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    a = args_parse()
    repo = Path(a.repo_root).resolve()
    base_dir = Path(a.base_model_dir or repo / "Checkpoints/Generators/UnlearnCanvas").resolve()
    classifier_dir = Path(a.classifier_dir or repo / "Checkpoints/Classifiers/UnlearnCanvas").resolve()
    independent_dir = Path(a.independent_root).resolve() / "Object/Base/ConAbl/Models"
    threshold_file = Path(a.threshold_file).resolve()
    output_root = Path(a.output_root).resolve()
    eval_dir = repo / "Evaluation/UnlearnCanvas"
    if not (eval_dir / "evaluate.py").is_file() or not (eval_dir / "sample.py").is_file():
        raise FileNotFoundError("Missing Evaluation/UnlearnCanvas/sample.py or evaluate.py")
    eval_source = (eval_dir / "evaluate.py").read_text()
    if "pretrained=False" not in eval_source:
        raise RuntimeError("Patch evaluate.py to timm.create_model(..., pretrained=False) before running (local .pth supplies weights).")

    th = json.loads(threshold_file.read_text())
    tmap = th.get("thresholds", {})
    missing = [c for c in CONCEPTS if c not in tmap or tmap[c].get("threshold_alpha") is None or not tmap[c].get("threshold_reached", False)]
    if missing:
        raise RuntimeError(f"Missing successful TIES-aware thresholds for: {missing}")
    if any(abs(float(tmap[c].get("top_k", -1)) - 0.20) > 1e-9 for c in CONCEPTS):
        raise RuntimeError("Pilot calibration must use top_k=0.20 for both Bears and Birds.")
    lambdas = [float(tmap[c]["threshold_alpha"]) for c in CONCEPTS]
    print("TIES-aware pilot coefficients:", dict(zip(CONCEPTS, lambdas)), flush=True)

    merge_dir = repo / "Regularizers/Merge"
    sys.path.insert(0, str(merge_dir))
    from src.ties import ties_merge

    for c in CONCEPTS:
        p = independent_dir / c / "delta.bin"
        if not p.is_file():
            raise FileNotFoundError(f"Missing independent checkpoint (not sequential/simultaneous): {p}")
    print("Loading original UNet weights on CPU...", flush=True)
    unet = UNet2DConditionModel.from_pretrained(str(base_dir), subfolder="unet", torch_dtype=torch.float32)
    full_base = {k: v.detach().cpu().float() for k, v in unet.state_dict().items()}
    del unet
    task_dicts = []
    for c in CONCEPTS:
        raw = load_state(independent_dir / c / "delta.bin")
        kv = {k: v for k, v in raw.items() if any(x in k for x in KEY_FILTER)}
        task_dicts.append(kv)
    if set(task_dicts[0]) != set(task_dicts[1]):
        raise RuntimeError("Bears and Birds independent KV checkpoint key sets differ.")

    # Use official endpoint settings from Independent/Object/Merge/TIES/ConAbl.sh.
    baseline_lambda = 1.25
    top_k = 0.20
    variants = {
        "OriginalTIES": baseline_lambda,
        "TIESAwareAdaptiveTIES": lambdas,
    }
    merged_paths: dict[str, Path] = {}
    for variant, coeffs in variants.items():
        merged = ties_merge(
            base_state_dict=full_base,
            ckpt_state_dicts=task_dicts,
            key_filter=KEY_FILTER,
            lambda_val=coeffs,
            top_k=top_k,
            merge_func="mean",
        )
        filtered = {k: v.detach().cpu().float().contiguous() for k, v in merged.items() if any(x in k for x in KEY_FILTER)}
        out_dir = output_root / variant / "thruBirds"
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "merged_unet.pth"
        torch.save(filtered, ckpt_path)
        meta = {
            "domain": "object", "endpoint": "Birds", "concepts": CONCEPTS,
            "variant": variant, "baseline_lambda": baseline_lambda,
            "lambda_by_concept": dict(zip(CONCEPTS, [baseline_lambda, baseline_lambda] if variant == "OriginalTIES" else coeffs)),
            "top_k": top_k, "merge_func": "mean", "key_filter": KEY_FILTER,
            "threshold_file": str(threshold_file),
            "parameter_drift": drift(full_base, filtered),
            "checkpoint": str(ckpt_path),
        }
        (out_dir / "merge_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        merged_paths[variant] = ckpt_path
        print(f"Saved {variant}: {ckpt_path}", flush=True)

    del full_base, task_dicts
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Reuse the earlier Original TIES run only if its complete images + metrics exist;
    # otherwise generate a fresh matched baseline alongside the adaptive variant.
    reuse = Path(a.baseline_reuse_dir).resolve()
    reuse_images = reuse / "images"
    reuse_metrics = reuse / "metrics"
    expected = 5 * len(RETAIN_STYLES) * (len(CONCEPTS) + len(RETAIN_OBJECTS))  # 600
    if count_jpg(reuse_images) == expected and (reuse_metrics / "summary.json").is_file():
        print(f"Reusing existing OriginalTIES thruBirds evaluation: {reuse}", flush=True)
        result_dirs = {"OriginalTIES": reuse}
    else:
        print("No complete cached baseline; will generate OriginalTIES pilot images.", flush=True)
        result_dirs = {"OriginalTIES": output_root / "OriginalTIES" / "thruBirds"}

    result_dirs["TIESAwareAdaptiveTIES"] = output_root / "TIESAwareAdaptiveTIES" / "thruBirds"
    object_subset = json.dumps(CONCEPTS + RETAIN_OBJECTS, separators=(",", ":"))
    style_subset = json.dumps(RETAIN_STYLES, separators=(",", ":"))
    unlearn_json = json.dumps(CONCEPTS, separators=(",", ":"))
    retain_json = json.dumps(RETAIN_OBJECTS, separators=(",", ":"))
    cross_json = json.dumps(RETAIN_STYLES, separators=(",", ":"))

    metric_summaries = {}
    for variant, result_dir in result_dirs.items():
        result_dir.mkdir(parents=True, exist_ok=True)
        images = result_dir / "images"
        metrics = result_dir / "metrics"
        metrics.mkdir(parents=True, exist_ok=True)
        if count_jpg(images) < expected:
            run([
                a.python, str(eval_dir / "sample.py"),
                "--unet_ckpt_path", str(merged_paths[variant]),
                "--output_dir", str(images),
                "--objects_subset", object_subset,
                "--styles_subset", style_subset,
                "--pipeline_dir", str(base_dir),
            ])
        n = count_jpg(images)
        if n != expected:
            raise RuntimeError(f"{variant}: expected {expected} images, found {n} in {images}")
        summary_file = metrics / "summary.json"
        if not summary_file.is_file():
            run([
                a.python, str(eval_dir / "evaluate.py"),
                "--input_dir", str(images),
                "--output_dir", str(metrics),
                "--eval_classifier_dir", str(classifier_dir),
                "--unlearn", unlearn_json,
                "--retain", retain_json,
                "--cross_retain", cross_json,
            ])
        metric_summaries[variant] = json.loads(summary_file.read_text())

    comparison = {
        "pilot": "object continual unlearning thruBirds",
        "concepts": CONCEPTS,
        "top_k": top_k,
        "original_ties_lambda": baseline_lambda,
        "adaptive_lambdas": dict(zip(CONCEPTS, lambdas)),
        "metrics": metric_summaries,
        "parameter_drift": {
            variant: json.loads((output_root / variant / "thruBirds" / "merge_metadata.json").read_text())["parameter_drift"]
            for variant in ["OriginalTIES", "TIESAwareAdaptiveTIES"]
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "pilot_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print("\nPILOT COMPLETE")
    print(json.dumps({k: v for k, v in metric_summaries.items()}, indent=2))
    print(f"Comparison: {output_root / 'pilot_comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
