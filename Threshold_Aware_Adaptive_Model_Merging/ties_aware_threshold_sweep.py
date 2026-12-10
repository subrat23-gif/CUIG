#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from diffusers import UNet2DConditionModel

OBJECTS = [
    "Bears", "Birds", "Cats", "Dogs", "Fishes", "Frogs", "Jellyfish",
    "Rabbits", "Sandwiches", "Statues", "Towers", "Waterfalls",
]
STYLES = [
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

# It restricts the checkpoints params loaded by our script to UNET cross attention key and value projection layers
KEY_FILTER = ("attn2.to_k", "attn2.to_v")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", default="/home/dse_413/CUIG")
    p.add_argument("--base-model-dir", default=None)
    p.add_argument("--classifier-dir", default=None)
    p.add_argument("--independent-root", default="/home/dse_413/cuig_outputs/Independent")
    p.add_argument("--output-root", default="/home/dse_413/cuig_outputs/ThresholdAwareMerging/TIESAwareThresholdSweeps")
    p.add_argument("--domain", choices=["object", "style"], required=True)
    p.add_argument("--concept", required=True)

    # WE ADDED THESE EXTRA CONFIGURABLE PARAMS FOR COEFF SEARCH
    p.add_argument("--top-k", type=float, required=True,
                   help="TIES top-k fraction used for this calibration; e.g. 0.20")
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


def tag(x: float) -> str:
    return f"{x:.2f}".replace("-", "m").replace(".", "p")

# This fucntion writes safely the experimenting results to json file
def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    #Creates a temporary file name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
# The above function is required in case the program crashes midway 

# This function loads the indepoendent checkpoints and extracts the parameters we want to calibrate
def load_state(path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "unet" in obj:
        obj = obj["unet"]
    if not isinstance(obj, dict):
        raise ValueError(f"Expected state dict in {path}")
    out = {k: v.detach().cpu().float().contiguous()
           for k, v in obj.items() #iterates over params names and values
           if isinstance(v, torch.Tensor) and any(f in k for f in KEY_FILTER)} #Keeps only names containing attn2.to_k or attn2.to_v
    if not out:
        raise ValueError(f"No attn2.to_k/to_v parameters found in {path}")
    return out


def count_jpg(path: Path) -> int:
    return len(list(path.glob("*.jpg"))) if path.exists() else 0


def main() -> None:
    args = parse_args()
    concepts = OBJECTS if args.domain == "object" else STYLES
    if args.concept not in concepts:
        raise ValueError(f"Unknown {args.domain} concept {args.concept!r}")
    if not (0.0 < args.top_k <= 1.0):
        raise ValueError("--top-k must be a fraction in (0, 1], e.g. 0.20")
    if args.alpha_max <= args.alpha_min or min(args.coarse_step, args.refine_step) <= 0:
        raise ValueError("Invalid alpha range or sweep step")

    # .resolve() converts the file or directory into a clean absolute path following any symbolic link
    repo = Path(args.repo_root).resolve()
    base_dir = Path(args.base_model_dir or repo / "Checkpoints/Generators/UnlearnCanvas").resolve()
    classifier_dir = Path(args.classifier_dir or repo / "Checkpoints/Classifiers/UnlearnCanvas").resolve()
    ckpt = Path(args.independent_root).resolve() / args.domain.capitalize() / "Base/ConAbl/Models" / args.concept / "delta.bin"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing independent checkpoint: {ckpt}")
    if not (base_dir / "model_index.json").is_file():
        raise FileNotFoundError(f"Missing base pipeline: {base_dir}")
    for name in ("object_classifier.pth", "style_classifier.pth"):
        if not (classifier_dir / name).is_file():
            raise FileNotFoundError(f"Missing classifier: {classifier_dir / name}")

    eval_dir = repo / "Evaluation/UnlearnCanvas"
    eval_source = (eval_dir / "evaluate.py").read_text()
    if 'pretrained=False' not in eval_source:
        raise RuntimeError(
            "evaluate.py still creates the timm ViT with pretrained=True. "
            "Patch it to pretrained=False before running, because local classifier .pth files supply weights."
        )

    merge_dir = repo / "Regularizers/Merge"
    sys.path.insert(0, str(merge_dir))
    sys.path.insert(0, str(eval_dir))
    from src.ties import ties_merge  # exact released TIES implementation
    from sample import load_sampling_pipeline, disable_safety_checker, generate_unlearncanvas_images, resolve_device
    from evaluate import build_image_transform, evaluate_single_task, resolve_device as eval_resolve_device

    if args.domain == "object":
        task = "object"
        styles = RETAIN_STYLES
        objects = [args.concept]
        expected = len(args.seed) * len(styles) * len(objects)
    else:
        task = "style"
        styles = [args.concept]
        objects = RETAIN_OBJECTS
        expected = len(args.seed) * len(styles) * len(objects)

    print(f"Domain={args.domain}, concept={args.concept}, top_k={args.top_k}, target_UA={args.target_ua}")
    independent = load_state(ckpt)
    print(f"Loaded {len(independent)} independent KV tensors: {ckpt}")

    print(f"Loading base UNet on CPU: {base_dir}")
    # Loading this from HuggingFace diffuser library , loads pretrained models weight and config
    base_unet = UNet2DConditionModel.from_pretrained(
        str(base_dir), subfolder="unet", torch_dtype=torch.float32
    )

    full_base_state = base_unet.state_dict() # extract the parameter dictionary
    base_kv: dict[str, torch.Tensor] = {}
    for key, value in independent.items():
        if key not in full_base_state:
            raise KeyError(f"Independent checkpoint key missing from base UNet: {key}")
        if tuple(value.shape) != tuple(full_base_state[key].shape):
            raise ValueError(f"Shape mismatch for {key}: {tuple(value.shape)} vs {tuple(full_base_state[key].shape)}")
        base_kv[key] = full_base_state[key].detach().cpu().float().clone() #Stores a CPU float32 copy of the corresponding original pretrained parameter
    del full_base_state, base_unet
    gc.collect()

    root = Path(args.output_root).resolve() / args.domain.capitalize() / args.concept
    root.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    pipe = load_sampling_pipeline(str(base_dir), device)
    disable_safety_checker(pipe)
    pipe.unet.eval()
    pipe.text_encoder.eval()

    eval_device = eval_resolve_device(args.device)
    transform = build_image_transform()
    tested: dict[float, dict[str, Any]] = {}

    # Input : One Coefficient , O/p: Dictionary ccontaining evaluation metrics
    def evaluate_alpha(alpha: float) -> dict[str, Any]:
        alpha = round(float(alpha), 6)
        if alpha in tested:
            return tested[alpha] # If this coefficient has already been evaluated, return its cached result.
        point_dir = root / f"lambda_{tag(alpha)}"
        image_dir = point_dir / "images"
        metric_dir = point_dir / "metrics"
        image_dir.mkdir(parents=True, exist_ok=True)
        metric_dir.mkdir(parents=True, exist_ok=True)
        metric_file = metric_dir / f"{task}_results.json"

        # Use the official TIES merge path for a single task vector. With one row,
        # sign resolution/disjoint mean retain the top-k-masked vector exactly.
        merged = ties_merge(
            base_state_dict=base_kv, #original pretrained parameters
            ckpt_state_dicts=[independent], # independent unlearned checkpoints
            key_filter=None,
            lambda_val=[alpha], # alpha is the scaling coeff applied to task vector
            top_k=args.top_k, # fraction of updates retained during training
            merge_func="mean", # aggregation func for sign consistent update
        )
        # contigous rearranges the elements so tht they are stored in a single unbroken block of memeory
        merged = {k: v.detach().cpu().float().contiguous() for k, v in merged.items()}
        torch.save(merged, point_dir / "ties_calibrated_kv.pth")
        missing, unexpected = pipe.unet.load_state_dict(merged, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected UNet keys for lambda={alpha}: {unexpected[:5]}")
        print(f"[lambda={alpha:.2f}] loaded {len(merged)} TIES tensors; other UNet keys missing={len(missing)}")

        if count_jpg(image_dir) < expected:
            generate_unlearncanvas_images(
                pipe=pipe,
                output_dir=str(image_dir),
                styles_subset=styles,
                objects_subset=objects,
                seeds=args.seed,
                resolution=args.resolution,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
            )
        n_images = count_jpg(image_dir)
        if n_images != expected:
            raise RuntimeError(f"lambda={alpha:.2f}: {n_images}/{expected} images at {image_dir}")

        cached = None
        if metric_file.is_file():
            cached = json.loads(metric_file.read_text())
            if int(cached.get("eval_count", {}).get(args.concept, 0)) != expected:
                cached = None
        if cached is None:
            result = evaluate_single_task(
                task=task,
                input_dir=str(image_dir),
                output_dir=str(metric_dir),
                seed_list=args.seed,
                styles_available_subset=styles,
                objects_available_subset=objects,
                eval_classifier_dir=str(classifier_dir),
                device=eval_device,
                image_transform=transform,
            )
        else:
            result = cached

        ## Calculate The Unlearning Accuracy
        count = int(result["eval_count"][args.concept]) # Extract the number of evaluated images.
        accuracy = float(result["acc"][args.concept]) # Extract classifier accuracy for the target concept.
        ua = 100.0 - accuracy # Convert classifier accuracy into unlearning accuracy.


        if count != expected:
            raise RuntimeError(f"lambda={alpha:.2f}: evaluated {count}/{expected} images")
       
        # Records the performance of every tested coeff
        row = {"lambda": alpha, "top_k": args.top_k, "accuracy": accuracy,
               "ua": round(ua, 4), "eval_count": count, "target_ua": args.target_ua}
        tested[alpha] = row
        print(f"[lambda={alpha:.2f}, top_k={args.top_k:.2f}] accuracy={accuracy:.2f}% UA={ua:.2f}% ({count} images)")
        return row

    # Evaluate increasing coarse coefficients and stop at the first passing point.
    coarse = []
    n_steps = int(math.floor((args.alpha_max - args.alpha_min) / args.coarse_step + 1e-8))
    coarse = [round(args.alpha_min + i * args.coarse_step, 6) for i in range(n_steps + 1)]
    if coarse[-1] < args.alpha_max - 1e-6:
        coarse.append(round(args.alpha_max, 6))

    first_pass = None
    previous_coarse = None
    print(f"Ascending coarse sweep: {coarse}")
    for alpha in coarse:
        row = evaluate_alpha(alpha)
        if row["ua"] >= args.target_ua:
            first_pass = alpha
            break
        previous_coarse = alpha

    threshold = None
    if first_pass is not None:
        if previous_coarse is not None and first_pass > previous_coarse:
            # Refine the first coarse interval, in ascending order, and stop at first pass.
            fine = []
            x = previous_coarse + args.refine_step
            while x < first_pass - 1e-8:
                fine.append(round(x, 6))
                x += args.refine_step
            for alpha in fine:
                row = evaluate_alpha(alpha)
                if row["ua"] >= args.target_ua:
                    first_pass = alpha
                    break
        threshold = first_pass
    else:
        print(f"WARNING: target UA not reached up to lambda={args.alpha_max:.2f}")

    rows = [tested[k] for k in sorted(tested)]
    csv_path = root / "ties_aware_threshold_sweep.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["lambda", "top_k", "accuracy", "ua", "eval_count", "target_ua"])
        writer.writeheader()
        writer.writerows(rows)

    result_payload = {
        "domain": args.domain,
        "concept": args.concept,
        "independent_checkpoint": str(ckpt),
        "calibration": "released TIES single-task path: scale -> top-k -> sign resolution -> disjoint mean",
        "top_k": args.top_k,
        "target_ua": args.target_ua,
        "lambda_range": [args.alpha_min, args.alpha_max],
        "coarse_step": args.coarse_step,
        "refine_step": args.refine_step,
        "threshold_lambda": threshold,
        "threshold_reached": threshold is not None,
        "tested_points": rows,
        "expected_images_per_point": expected,
        "seeds": args.seed,
    }
    atomic_json(root / "ties_aware_threshold_result.json", result_payload)

    domain_file = Path(args.output_root).resolve() / args.domain.capitalize() / "thresholds.json"
    payload: dict[str, Any] = {"domain": args.domain, "calibration": "single-task official TIES path", "thresholds": {}}
    if domain_file.exists():
        payload = json.loads(domain_file.read_text())
    payload.setdefault("thresholds", {})[args.concept] = {
        "threshold_alpha": threshold,
        "threshold_reached": threshold is not None,
        "target_ua": args.target_ua,
        "top_k": args.top_k,
        "result_file": str(root / "ties_aware_threshold_result.json"),
    }
    payload["domain"] = args.domain
    payload["calibration"] = "single-task official TIES path"
    atomic_json(domain_file, payload)
    print(f"\nTIES-AWARE THRESHOLD: {args.domain}/{args.concept} lambda*={threshold}")
    print(f"Detailed CSV: {csv_path}")
    print(f"Threshold file: {domain_file}")

    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
