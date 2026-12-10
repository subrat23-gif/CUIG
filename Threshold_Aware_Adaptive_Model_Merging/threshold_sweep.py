#!/usr/bin/env python3
"""Per-concept interpolation-coefficient sweep for CUIG/UnlearnCanvas.

For an independently-unlearned ConAbl checkpoint, evaluate
    W(alpha) = W_base + alpha * (W_independent - W_base)
using the exact UnlearnCanvas sampler and the repository's ViT evaluator.

One concept is evaluated at a time. Object concepts are sampled across the 12
retained styles and five official seeds; style concepts are sampled across the
8 retained objects and five official seeds. Only the matching domain
classifier is run, so threshold estimation does not waste time evaluating
missing benchmark combinations.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
from diffusers import UNet2DConditionModel

OBJECT_CONCEPTS = [
    "Bears", "Birds", "Cats", "Dogs", "Fishes", "Frogs", "Jellyfish",
    "Rabbits", "Sandwiches", "Statues", "Towers", "Waterfalls",
]
STYLE_CONCEPTS = [
    "Abstractionism", "Byzantine", "Cartoon", "Cold_Warm", "Ukiyoe",
    "Van_Gogh", "Neon_Lines", "Picasso", "On_Fire", "Magic_Cube",
    "Winter", "Vibrant_Flow",
]
RETAIN_OBJECTS = [
    "Architectures", "Butterfly", "Flame", "Flowers", "Horses", "Human",
    "Sea", "Trees",
]
RETAIN_STYLES = [
    "Blossom_Season", "Rust", "Crayon", "Fauvism", "Superstring",
    "Red_Blue_Ink", "Gorgeous_Love", "French", "Joy", "Greenfield",
    "Expressionism", "Impressionism",
]
KEY_FILTER = ("attn2.to_k", "attn2.to_v")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", default="/home/dse_413/CUIG")
    p.add_argument("--base-model-dir", default=None)
    p.add_argument("--classifier-dir", default=None)
    p.add_argument("--independent-root", default="/home/dse_413/cuig_outputs/Independent")
    p.add_argument("--output-root", default="/home/dse_413/cuig_outputs/ThresholdAwareMerging")
    p.add_argument("--domain", choices=["object", "style"], required=True)
    p.add_argument("--concept", required=True)
    p.add_argument("--alpha-min", type=float, default=0.0)
    p.add_argument("--alpha-max", type=float, default=3.0)
    p.add_argument("--coarse-step", type=float, default=0.25)
    p.add_argument("--refine-step", type=float, default=0.05)
    p.add_argument("--target-ua", type=float, default=99.0)
    p.add_argument("--seed", type=int, nargs="+", default=[188, 288, 588, 688, 888])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--guidance-scale", type=float, default=9.0)
    p.add_argument("--num-inference-steps", type=int, default=100)
    p.add_argument("--resolution", type=int, default=512)
    return p.parse_args()


def alpha_tag(alpha: float) -> str:
    return f"{alpha:.2f}".replace("-", "m").replace(".", "p")


def load_wrapped_unet_state(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"Independent checkpoint not found: {path}")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "unet" in obj:
        obj = obj["unet"]
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"Expected a non-empty UNet state dict in {path}")
    state: dict[str, torch.Tensor] = {}
    for key, value in obj.items():
        if not isinstance(value, torch.Tensor):
            continue
        if not any(token in key for token in KEY_FILTER):
            continue
        state[key] = value.detach().cpu().float()
    if not state:
        raise ValueError(
            f"No attn2.to_k / attn2.to_v tensors found in {path}. "
            "This runner expects the repository's default kv-xattn ConAbl delta.bin."
        )
    return state


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def append_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["domain", "concept", "alpha", "accuracy", "ua", "eval_count", "target_ua"]
    existing: dict[str, dict[str, Any]] = {}
    if path.exists():
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                key = (row["domain"], row["concept"], row["alpha"])
                existing["|".join(key)] = row
    for row in rows:
        key = (row["domain"], row["concept"], f"{row['alpha']:.4f}")
        existing["|".join(key)] = {
            "domain": row["domain"], "concept": row["concept"],
            "alpha": f"{row['alpha']:.4f}", "accuracy": f"{row['accuracy']:.4f}",
            "ua": f"{row['ua']:.4f}", "eval_count": str(row["eval_count"]),
            "target_ua": f"{row['target_ua']:.4f}",
        }
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(existing):
            writer.writerow(existing[key])


def main() -> None:
    args = parse_args()
    concepts = OBJECT_CONCEPTS if args.domain == "object" else STYLE_CONCEPTS
    if args.concept not in concepts:
        raise ValueError(f"Unknown {args.domain} concept {args.concept!r}. Expected one of: {concepts}")
    if args.alpha_max <= args.alpha_min or args.coarse_step <= 0 or args.refine_step <= 0:
        raise ValueError("alpha-max must exceed alpha-min and both step sizes must be positive")

    repo = Path(args.repo_root).resolve()
    base_model_dir = Path(args.base_model_dir or repo / "Checkpoints/Generators/UnlearnCanvas").resolve()
    classifier_dir = Path(args.classifier_dir or repo / "Checkpoints/Classifiers/UnlearnCanvas").resolve()
    independent_root = Path(args.independent_root).resolve()
    independent_ckpt = (
        independent_root / args.domain.capitalize() / "Base" / "ConAbl"
        / "Models" / args.concept / "delta.bin"
    )
    if not independent_ckpt.is_file():
        raise FileNotFoundError(
            f"Missing independent {args.domain} checkpoint: {independent_ckpt}\n"
            "Do not substitute sequential or simultaneous checkpoints: threshold calibration "
            "requires each concept to be independently unlearned from the original base model."
        )
    if not (base_model_dir / "model_index.json").is_file():
        raise FileNotFoundError(f"Missing base model: {base_model_dir}")
    for name in ("object_classifier.pth", "style_classifier.pth"):
        if not (classifier_dir / name).is_file():
            raise FileNotFoundError(f"Missing evaluation classifier: {classifier_dir / name}")

    # Lazy-import the repository's exact sampler/evaluator only after CLI validation.
    eval_dir = repo / "Evaluation/UnlearnCanvas"
    sys.path.insert(0, str(eval_dir))
    from sample import (  # type: ignore
        resolve_device as sample_resolve_device,
        load_sampling_pipeline,
        disable_safety_checker,
        generate_unlearncanvas_images,
    )
    from evaluate import (  # type: ignore
        resolve_device as eval_resolve_device,
        build_image_transform,
        evaluate_single_task,
    )

    if args.domain == "object":
        task = "object"
        styles_subset = RETAIN_STYLES
        objects_subset = [args.concept]
        expected_images = len(args.seed) * len(styles_subset) * len(objects_subset)
    else:
        task = "style"
        styles_subset = [args.concept]
        objects_subset = RETAIN_OBJECTS
        expected_images = len(args.seed) * len(styles_subset) * len(objects_subset)

    independent = load_wrapped_unet_state(independent_ckpt)
    print(f"Loaded {len(independent)} KV cross-attention tensors from {independent_ckpt}")

    # Load base UNet in FP32 on CPU so interpolation is computed against the
    # original checkpoint's stored precision, not rounded FP16 sampler weights.
    print(f"Loading base UNet for interpolation from {base_model_dir}")
    base_unet = UNet2DConditionModel.from_pretrained(
        str(base_model_dir), subfolder="unet", torch_dtype=torch.float32
    )
    base_state = base_unet.state_dict()
    base_params: dict[str, torch.Tensor] = {}
    for key, unlearned_tensor in independent.items():
        if key not in base_state:
            raise KeyError(f"Checkpoint key {key!r} is absent from the base UNet")
        if tuple(base_state[key].shape) != tuple(unlearned_tensor.shape):
            raise ValueError(f"Shape mismatch for {key}: base={tuple(base_state[key].shape)}, independent={tuple(unlearned_tensor.shape)}")
        base_params[key] = base_state[key].detach().cpu().float().clone()
    del base_state, base_unet
    gc.collect()

    output_root = Path(args.output_root).resolve() / "ThresholdSweeps" / args.domain.capitalize() / args.concept
    output_root.mkdir(parents=True, exist_ok=True)
    results_by_alpha: dict[str, dict[str, Any]] = {}

    # Read existing per-alpha evaluator outputs so an interrupted sweep can resume.
    def metric_path(alpha: float) -> Path:
        return output_root / f"alpha_{alpha_tag(alpha)}" / "metrics" / f"{task}_results.json"

    def load_metric(alpha: float) -> dict[str, Any] | None:
        mp = metric_path(alpha)
        if not mp.is_file():
            return None
        payload = json.loads(mp.read_text())
        key = args.concept
        count = int(payload.get("eval_count", {}).get(key, 0))
        if count != expected_images:
            return None
        return payload

    def generate(alphas: list[float]) -> None:
        if not alphas:
            return
        device = sample_resolve_device(args.device)
        pipe = load_sampling_pipeline(str(base_model_dir), device)
        disable_safety_checker(pipe)
        pipe.unet.eval()
        pipe.text_encoder.eval()
        unet_state = pipe.unet.state_dict()
        for alpha in alphas:
            alpha = round(float(alpha), 6)
            img_dir = output_root / f"alpha_{alpha_tag(alpha)}" / "images"
            metrics_dir = output_root / f"alpha_{alpha_tag(alpha)}" / "metrics"
            img_dir.mkdir(parents=True, exist_ok=True)
            metrics_dir.mkdir(parents=True, exist_ok=True)
            # Persist exactly the interpolated trainable tensors for traceability.
            scaled_cpu: dict[str, torch.Tensor] = {}
            scaled_device: dict[str, torch.Tensor] = {}
            for key, base_tensor in base_params.items():
                value = base_tensor + alpha * (independent[key] - base_tensor)
                scaled_cpu[key] = value.contiguous()
                scaled_device[key] = value.to(device=unet_state[key].device, dtype=unet_state[key].dtype)
            delta_file = output_root / f"alpha_{alpha_tag(alpha)}" / "interpolated_delta.bin"
            torch.save({"unet": scaled_cpu}, delta_file)
            missing, unexpected = pipe.unet.load_state_dict(scaled_device, strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected checkpoint keys at alpha={alpha}: {unexpected[:5]}")
            print(f"[alpha={alpha:.2f}] loaded {len(scaled_device)} tensors; missing={len(missing)} (expected for partial KV delta)")
            generate_unlearncanvas_images(
                pipe=pipe,
                output_dir=str(img_dir),
                styles_subset=styles_subset,
                objects_subset=objects_subset,
                seeds=args.seed,
                resolution=args.resolution,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
            )
            n_images = len(list(img_dir.glob("*.jpg")))
            if n_images != expected_images:
                raise RuntimeError(f"alpha={alpha:.2f}: generated {n_images}/{expected_images} images in {img_dir}")
        del pipe, unet_state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def evaluate(alphas: list[float]) -> None:
        if not alphas:
            return
        device = eval_resolve_device(args.device)
        transform = build_image_transform()
        for alpha in alphas:
            alpha = round(float(alpha), 6)
            existing = load_metric(alpha)
            if existing is None:
                img_dir = output_root / f"alpha_{alpha_tag(alpha)}" / "images"
                metrics_dir = output_root / f"alpha_{alpha_tag(alpha)}" / "metrics"
                results = evaluate_single_task(
                    task=task,
                    input_dir=str(img_dir),
                    output_dir=str(metrics_dir),
                    seed_list=args.seed,
                    styles_available_subset=styles_subset,
                    objects_available_subset=objects_subset,
                    eval_classifier_dir=str(classifier_dir),
                    device=device,
                    image_transform=transform,
                )
            else:
                results = existing
            key = args.concept
            count = int(results["eval_count"][key])
            accuracy = float(results["acc"][key])
            ua = 100.0 - accuracy
            if count != expected_images:
                raise RuntimeError(f"alpha={alpha:.2f}: evaluated {count}/{expected_images} images")
            results_by_alpha[f"{alpha:.4f}"] = {
                "alpha": alpha, "accuracy": accuracy, "ua": round(ua, 4), "eval_count": count
            }
            print(f"[alpha={alpha:.2f}] accuracy={accuracy:.2f}% UA={ua:.2f}% ({count} images)")

    coarse = []
    n = int(math.floor((args.alpha_max - args.alpha_min) / args.coarse_step + 1e-8))
    coarse = [round(args.alpha_min + i * args.coarse_step, 6) for i in range(n + 1)]
    if coarse[-1] < args.alpha_max - 1e-6:
        coarse.append(round(args.alpha_max, 6))

    pending_coarse = [a for a in coarse if load_metric(a) is None]
    print(f"Coarse sweep: {coarse}; target UA={args.target_ua:.2f}%")
    generate(pending_coarse)
    evaluate(coarse)

    successes = [a for a in coarse if results_by_alpha[f"{a:.4f}"]["ua"] >= args.target_ua]
    threshold = None
    fine_alphas: list[float] = []
    if successes:
        first_coarse_success = min(successes)
        previous = max((a for a in coarse if a < first_coarse_success), default=args.alpha_min)
        if first_coarse_success > previous + 1e-8:
            steps = int(math.ceil((first_coarse_success - previous) / args.refine_step))
            fine_alphas = [round(previous + i * args.refine_step, 6) for i in range(1, steps)]
            fine_alphas.append(first_coarse_success)
            fine_alphas = sorted(set(a for a in fine_alphas if a > previous + 1e-8))
            fine_alphas = [a for a in fine_alphas if a < first_coarse_success - 1e-8]
            pending_fine = [a for a in fine_alphas if load_metric(a) is None]
            generate(pending_fine)
            evaluate(fine_alphas)
        all_tested = sorted(float(x) for x in results_by_alpha)
        passing = [a for a in all_tested if results_by_alpha[f"{a:.4f}"]["ua"] >= args.target_ua]
        threshold = min(passing) if passing else first_coarse_success
    else:
        print(f"WARNING: target UA {args.target_ua:.2f}% not reached by alpha={args.alpha_max:.2f}.")

    ordered_rows = [results_by_alpha[k] for k in sorted(results_by_alpha, key=float)]
    csv_path = output_root / "threshold_sweep.csv"
    csv_rows = [
        {"domain": args.domain, "concept": args.concept, **r, "target_ua": args.target_ua}
        for r in ordered_rows
    ]
    append_csv(csv_path, csv_rows)
    result = {
        "domain": args.domain,
        "concept": args.concept,
        "independent_checkpoint": str(independent_ckpt),
        "target_ua": args.target_ua,
        "alpha_range": [args.alpha_min, args.alpha_max],
        "coarse_step": args.coarse_step,
        "refine_step": args.refine_step,
        "threshold_alpha": threshold,
        "threshold_reached": threshold is not None,
        "threshold_definition": "smallest tested alpha with UA >= target_ua; coarse grid followed by local refinement in the first passing coarse interval",
        "tested_points": ordered_rows,
        "expected_images_per_point": expected_images,
    }
    atomic_json(output_root / "threshold_result.json", result)

    domain_threshold_path = Path(args.output_root).resolve() / "ThresholdSweeps" / args.domain.capitalize() / "thresholds.json"
    existing_domain: dict[str, Any] = {"domain": args.domain, "target_ua": args.target_ua, "thresholds": {}}
    if domain_threshold_path.exists():
        existing_domain = json.loads(domain_threshold_path.read_text())
    existing_domain.setdefault("thresholds", {})[args.concept] = {
        "threshold_alpha": threshold,
        "threshold_reached": threshold is not None,
        "target_ua": args.target_ua,
        "result_file": str(output_root / "threshold_result.json"),
    }
    existing_domain["target_ua"] = args.target_ua
    existing_domain["coarse_step"] = args.coarse_step
    existing_domain["refine_step"] = args.refine_step
    atomic_json(domain_threshold_path, existing_domain)
    print(f"\nTHRESHOLD RESULT: {args.domain}/{args.concept} alpha*={threshold}")
    print(f"Detailed sweep: {output_root / 'threshold_sweep.csv'}")
    print(f"Domain threshold file: {domain_threshold_path}")


if __name__ == "__main__":
    main()
