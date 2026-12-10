#!/usr/bin/env python3
"""Build original-TIES and threshold-adaptive-TIES checkpoints for each prefix.

The original TIES top-k and endpoint lambda settings are copied from
BashScripts/Independent/{Object,Style}/Merge/TIES/ConAbl.sh. Both methods use
identical independent task vectors, key filter, top-k, and merge function;
the only intended difference is a global baseline lambda versus concept-wise
threshold lambdas.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from diffusers import UNet2DConditionModel

OBJECTS = ["Bears", "Birds", "Cats", "Dogs", "Fishes", "Frogs", "Jellyfish", "Rabbits", "Sandwiches", "Statues", "Towers", "Waterfalls"]
STYLES = ["Abstractionism", "Byzantine", "Cartoon", "Cold_Warm", "Ukiyoe", "Van_Gogh", "Neon_Lines", "Picasso", "On_Fire", "Magic_Cube", "Winter", "Vibrant_Flow"]
KEY_FILTER = ["attn2.to_k", "attn2.to_v"]

# Exact endpoint hyperparameter maps from the repository's Independent TIES launchers.
OBJECT_LAMBDA = {
    "Birds": 1.25, "Cats": 1.25, "Dogs": 1.25, "Fishes": 1.25,
    "Frogs": 1.25, "Jellyfish": 1.75, "Rabbits": 1.75,
    "Sandwiches": 2.25, "Statues": 2.25, "Towers": 2.75, "Waterfalls": 2.75,
}
OBJECT_TOPK = {
    "Birds": 0.20, "Cats": 0.80, "Dogs": 0.80, "Fishes": 0.40,
    "Frogs": 0.40, "Jellyfish": 0.60, "Rabbits": 0.60,
    "Sandwiches": 0.80, "Statues": 0.60, "Towers": 0.80, "Waterfalls": 0.80,
}
STYLE_LAMBDA = {
    "Byzantine": 1.25, "Cartoon": 1.25, "Cold_Warm": 1.75, "Ukiyoe": 1.75,
    "Van_Gogh": 1.75, "Neon_Lines": 2.25, "Picasso": 2.25,
    "On_Fire": 2.25, "Magic_Cube": 2.25, "Winter": 2.75, "Vibrant_Flow": 2.75,
}
STYLE_TOPK = {
    "Byzantine": 0.80, "Cartoon": 0.40, "Cold_Warm": 0.80, "Ukiyoe": 0.40,
    "Van_Gogh": 0.40, "Neon_Lines": 0.40, "Picasso": 0.80,
    "On_Fire": 0.60, "Magic_Cube": 0.40, "Winter": 0.40, "Vibrant_Flow": 0.40,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", default="/home/dse_413/CUIG")
    p.add_argument("--base-model-dir", default=None)
    p.add_argument("--independent-root", default="/home/dse_413/cuig_outputs/Independent")
    p.add_argument("--threshold-file", required=True)
    p.add_argument("--output-root", default="/home/dse_413/cuig_outputs/ThresholdAwareMerging")
    p.add_argument("--domain", choices=["object", "style"], required=True)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def unwrap_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "unet" in obj:
        obj = obj["unet"]
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict state checkpoint at {path}")
    return {k: v.detach().cpu().float() for k, v in obj.items() if isinstance(v, torch.Tensor)}


def drift_metrics(base: dict[str, torch.Tensor], merged: dict[str, torch.Tensor]) -> dict[str, Any]:
    sum_sq = 0.0
    sum_abs = 0.0
    base_sq = 0.0
    count = 0
    tensors = 0
    for key, value in merged.items():
        if key not in base:
            continue
        diff = value.detach().cpu().float() - base[key].detach().cpu().float()
        b = base[key].detach().cpu().float()
        sum_sq += float(torch.sum(diff * diff).item())
        sum_abs += float(torch.sum(diff.abs()).item())
        base_sq += float(torch.sum(b * b).item())
        count += diff.numel()
        tensors += 1
    l2 = sum_sq ** 0.5
    base_l2 = base_sq ** 0.5
    return {
        "merged_tensor_count": tensors,
        "merged_parameter_count": count,
        "absolute_l2_drift": l2,
        "relative_l2_drift": l2 / base_l2 if base_l2 else None,
        "mean_absolute_parameter_drift": sum_abs / count if count else None,
        "definition": "Drift measured only on merged attn2.to_k and attn2.to_v tensors: ||W_merged-W_base||2 and normalized by ||W_base||2.",
    }


def main() -> None:
    args = parse_args()
    concepts = OBJECTS if args.domain == "object" else STYLES
    lambda_map = OBJECT_LAMBDA if args.domain == "object" else STYLE_LAMBDA
    topk_map = OBJECT_TOPK if args.domain == "object" else STYLE_TOPK
    repo = Path(args.repo_root).resolve()
    base_dir = Path(args.base_model_dir or repo / "Checkpoints/Generators/UnlearnCanvas").resolve()
    independent_root = Path(args.independent_root).resolve() / args.domain.capitalize() / "Base" / "ConAbl" / "Models"
    threshold_file = Path(args.threshold_file).resolve()
    thresholds_payload = json.loads(threshold_file.read_text())
    if thresholds_payload.get("domain") not in (None, args.domain):
        raise ValueError(f"Threshold file domain={thresholds_payload.get('domain')} does not match {args.domain}")
    threshold_map = thresholds_payload.get("thresholds", {})
    missing_thresholds = [c for c in concepts if c not in threshold_map or threshold_map[c].get("threshold_alpha") is None]
    if missing_thresholds:
        raise RuntimeError(
            "Threshold calibration missing or failed for: " + ", ".join(missing_thresholds)
            + ". Widen --alpha-max / rerun those threshold sweeps before adaptive merging."
        )

    missing_ckpts = [str(independent_root / c / "delta.bin") for c in concepts if not (independent_root / c / "delta.bin").is_file()]
    if missing_ckpts:
        raise FileNotFoundError("Missing independent checkpoints (do not use sequential/simultaneous checkpoints):\n" + "\n".join(missing_ckpts))

    merge_code_dir = repo / "Regularizers/Merge"
    sys.path.insert(0, str(merge_code_dir))
    from src.ties import ties_merge  # type: ignore

    print(f"Loading original UNet weights from {base_dir}")
    base_unet = UNet2DConditionModel.from_pretrained(str(base_dir), subfolder="unet", torch_dtype=torch.float32)
    base_state = {k: v.detach().cpu().float() for k, v in base_unet.state_dict().items()}
    del base_unet

    checkpoints: dict[str, dict[str, torch.Tensor]] = {}
    reference_keys: set[str] | None = None
    for concept in concepts:
        path = independent_root / concept / "delta.bin"
        sd = unwrap_checkpoint(path)
        relevant = {k: v for k, v in sd.items() if any(f in k for f in KEY_FILTER)}
        if not relevant:
            raise ValueError(f"No attention key/value tensors found in {path}")
        current_keys = set(relevant)
        if reference_keys is None:
            reference_keys = current_keys
        elif current_keys != reference_keys:
            missing = sorted(reference_keys - current_keys)
            extra = sorted(current_keys - reference_keys)
            raise ValueError(
                f"Independent checkpoint key sets differ for {concept}. "
                f"Missing={missing[:5]}, extra={extra[:5]}. "
                "All task vectors must use the same trainable parameter group."
            )
        for key, tensor in relevant.items():
            if key not in base_state:
                raise KeyError(f"{key} from {path} is absent in base UNet")
            if tensor.shape != base_state[key].shape:
                raise ValueError(f"Shape mismatch for {key} in {path}")
        checkpoints[concept] = relevant
        print(f"Loaded {concept}: {len(relevant)} key/value tensors")

    output_base = Path(args.output_root).resolve() / args.domain.capitalize()
    for index in range(1, len(concepts)):
        prefix = concepts[: index + 1]
        endpoint = prefix[-1]
        # Released TIES launcher has no hyperparameter entry for first endpoint;
        # prefixes start at two concepts to match the original baseline exactly.
        if endpoint not in lambda_map or endpoint not in topk_map:
            raise KeyError(f"No original TIES lambda/top-k mapping for endpoint {endpoint}")
        baseline_lambda = float(lambda_map[endpoint])
        top_k = float(topk_map[endpoint])
        checkpoint_dicts = [checkpoints[c] for c in prefix]
        adaptive_lambdas = [float(threshold_map[c]["threshold_alpha"]) for c in prefix]

        print(f"\nPrefix thru{endpoint}: concepts={prefix}")
        print(f"Original TIES: lambda={baseline_lambda:.3f}, top_k={top_k:.3f}")
        print("Adaptive concept lambdas:", dict(zip(prefix, adaptive_lambdas)))

        variants = {
            "OriginalTIES": [baseline_lambda] * len(prefix),
            "ThresholdAdaptiveTIES": adaptive_lambdas,
        }
        for variant, lambdas in variants.items():
            merged = ties_merge(
                base_state_dict=base_state,
                ckpt_state_dicts=checkpoint_dicts,
                key_filter=KEY_FILTER,
                lambda_val=lambdas,
                top_k=top_k,
                merge_func="mean",
            )
            filtered = {
                k: v.detach().cpu().float().contiguous()
                for k, v in merged.items()
                if any(f in k for f in KEY_FILTER)
            }
            if not filtered:
                raise RuntimeError(f"TIES produced no filtered weights for {variant} thru{endpoint}")
            out_dir = output_base / variant / f"thru{endpoint}"
            out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = out_dir / "merged_unet.pth"
            torch.save(filtered, ckpt_path)
            metadata = {
                "domain": args.domain,
                "endpoint": endpoint,
                "concepts": prefix,
                "variant": variant,
                "lambda_by_concept": dict(zip(prefix, lambdas)),
                "baseline_global_lambda": baseline_lambda,
                "top_k": top_k,
                "merge_method": "TIES",
                "merge_func": "mean",
                "key_filter": KEY_FILTER,
                "source_checkpoints": {c: str(independent_root / c / "delta.bin") for c in prefix},
                "threshold_file": str(threshold_file),
                "checkpoint": str(ckpt_path),
                "parameter_drift": drift_metrics(base_state, filtered),
            }
            (out_dir / "merge_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"Saved {variant} checkpoint: {ckpt_path}")
            print(f"Relative L2 drift: {metadata['parameter_drift']['relative_l2_drift']}")

    print(f"\nMERGING COMPLETE: {output_base}")


if __name__ == "__main__":
    main()
