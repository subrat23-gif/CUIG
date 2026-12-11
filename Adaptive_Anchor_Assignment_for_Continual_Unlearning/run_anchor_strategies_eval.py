#!/usr/bin/env python3
"""Orchestrate Shared / Independent / Adaptive anchor-assignment strategies
end-to-end and evaluate them exactly the way task_1's merge/eval scripts do.

Memory design
-------------
Every GPU-heavy stage (training, image sampling, classifier evaluation) is
launched as its own `subprocess.run([...])` call -- the same pattern already
used in task_1/taam_full_object_merge_eval.py. A fresh process gets a fresh
CUDA context and guarantees the previous stage's allocations are fully
released by the OS before the next stage starts; nothing we do in-process can
leak across stages. Given 7GB free with 7GB already in use elsewhere, this
is the single most important guarantee: one stage's fp16 pipeline (~2GB) plus
activations never overlaps with another's in memory, no matter what either
script's own cleanup code does or forgets to do.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent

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
STRATEGIES = ["Shared", "Independent", "Adaptive"]   # "AdaptiveStatic" = optional ablation


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", default="/home/dse_413/CUIG")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--domain", choices=["object", "style"], required=True)
    p.add_argument("--output-root", default="/home/dse_413/cuig_outputs/AdaptiveAnchor_v2")
    p.add_argument("--base-model-dir", default=None)
    p.add_argument("--classifier-dir", default=None)
    p.add_argument("--steps-per-concept", type=int, default=400)
    p.add_argument("--num-anchor-images", type=int, default=24)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--strategies", nargs="+", default=STRATEGIES,
                    choices=["Shared", "Independent", "Adaptive", "AdaptiveStatic"])
    p.add_argument("--skip-training", action="store_true",
                    help="Reuse existing per-step checkpoints; only (re)run evaluation.")
    p.add_argument("--seeds", type=int, nargs="+", default=[188, 288],
                    help="Sampling seeds for UA/RA. The paper protocol uses 5; 2 keeps the 36 "
                         "(strategy x endpoint) evaluations affordable on a shared GPU.")
    p.add_argument("--eval-endpoints", type=int, nargs="+", default=[4, 8, 12],
                    help="1-based sequential steps at which UA/RA-I/RA-C are measured. Drift and "
                         "update similarity are computed for EVERY step (no images needed).")
    p.add_argument("--early-stop", action="store_true",
                    help="Train each concept until target UA >= --ua-threshold (or the cap).")
    p.add_argument("--ua-check-interval", type=int, default=100)
    p.add_argument("--ua-threshold", type=float, default=99.0)
    p.add_argument("--ua-seeds", type=int, nargs="+", default=[188])
    p.add_argument("--ua-infer-steps", type=int, default=50)
    return p.parse_args()


def run(cmd: list[str], cwd: Path) -> None:
    import subprocess
    print("\nRUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def json_array(items: list[str]) -> str:
    return json.dumps(items, separators=(",", ":"))


def count_jpg(d: Path) -> int:
    return len(list(d.glob("*.jpg"))) if d.exists() else 0


def finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def main() -> None:
    args = parse_args()
    repo = Path(args.repo_root).resolve()
    base_model_dir = Path(args.base_model_dir or repo / "Checkpoints/Generators/UnlearnCanvas").resolve()
    classifier_dir = Path(args.classifier_dir or repo / "Checkpoints/Classifiers/UnlearnCanvas").resolve()
    eval_dir = repo / "Evaluation/UnlearnCanvas"
    output_root = Path(args.output_root).resolve() / args.domain.capitalize()
    output_root.mkdir(parents=True, exist_ok=True)

    concepts = OBJECT_CONCEPTS if args.domain == "object" else STYLE_CONCEPTS
    retain_in_domain = RETAIN_OBJECTS if args.domain == "object" else RETAIN_STYLES
    retain_cross_domain = RETAIN_STYLES if args.domain == "object" else RETAIN_OBJECTS

    # 1) Static assignments (CPU-only). Adaptive does NOT use these: it picks online.
    run([
        args.python, str(HERE / "anchor_assignment.py"),
        "--repo-root", str(repo), "--base-model-dir", str(base_model_dir),
        "--domain", args.domain, "--output-root", str(output_root.parent),
        "--device", "cpu",
    ], cwd=HERE)

    strategy_results: dict[str, Any] = {}
    for strategy in args.strategies:
        dynamic = strategy == "Adaptive"
        # Adaptive reads only concept_order / candidate_pool from the Shared file.
        assignment_path = (output_root / f"{'shared' if dynamic else strategy.lower()}_anchor_assignment.json").resolve()
        strategy_out = output_root / strategy
        strategy_out.mkdir(parents=True, exist_ok=True)

        # 2) Sequential training; --resume makes a relaunch continue, not restart.
        if not args.skip_training:
            cmd = [
                args.python, str(HERE / "train_adaptive_conabl.py"),
                "--repo-root", str(repo), "--base-model-dir", str(base_model_dir),
                "--anchor-assignment", str(assignment_path), "--domain", args.domain,
                "--output-root", str(strategy_out),
                "--steps-per-concept", str(args.steps_per_concept),
                "--num-anchor-images", str(args.num_anchor_images),
                "--device", args.device, "--resume",
            ]
            if dynamic:
                cmd.append("--dynamic-adaptive")
            if args.early_stop:
                cmd += ["--early-stop", "--ua-check-interval", str(args.ua_check_interval),
                        "--ua-threshold", str(args.ua_threshold), "--ua-infer-steps", str(args.ua_infer_steps),
                        "--classifier-dir", str(classifier_dir), "--ua-seeds", *[str(x) for x in args.ua_seeds]]
            run(cmd, cwd=HERE)

        training_log = json.loads((strategy_out / "training_log.json").read_text())
        bad = [r["step"] for r in training_log
               if not (finite(r["final_loss"]) and finite(r["cumulative_drift_relative"]))]
        if bad or len(training_log) != len(concepts):
            raise RuntimeError(f"[{strategy}] training log invalid (non-finite steps {bad}, "
                               f"{len(training_log)}/{len(concepts)} steps). Not evaluating.")

        # 3) Per-step drift rows (no images needed) + UA/RA at chosen endpoints.
        rows: list[dict[str, Any]] = []
        cumulative: list[str] = []
        for record in training_log:
            cumulative.append(record["concept"])
            row = {
                "strategy": strategy, "domain": args.domain, "step": record["step"],
                "concept": record["concept"], "anchor": record["anchor"],
                "cumulative_drift_relative": record["cumulative_drift_relative"],
                "step_update_l2": record["step_update_l2"],
                "updates_used": record.get("updates_used"), "early_stopped": record.get("early_stopped"),
                "UA": None, "IRA": None, "CRA": None,
            }
            if record["step"] in args.eval_endpoints:
                if args.domain == "object":
                    objects_subset, styles_subset = cumulative + RETAIN_OBJECTS, RETAIN_STYLES
                else:
                    objects_subset, styles_subset = RETAIN_OBJECTS, cumulative + RETAIN_STYLES
                expected_images = len(args.seeds) * len(objects_subset) * len(styles_subset)
                step_dir = strategy_out / f"eval_thru_{record['concept']}"
                image_dir, metrics_dir = step_dir / "images", step_dir / "metrics"
                image_dir.mkdir(parents=True, exist_ok=True)
                metrics_dir.mkdir(parents=True, exist_ok=True)
                if count_jpg(image_dir) < expected_images:
                    run([
                        args.python, str(eval_dir / "sample.py"),
                        "--unet_ckpt_path", str(Path(record["checkpoint"])),
                        "--output_dir", str(image_dir),
                        "--objects_subset", json_array(objects_subset),
                        "--styles_subset", json_array(styles_subset),
                        "--pipeline_dir", str(base_model_dir),
                        "--seed", *[str(x) for x in args.seeds],
                    ], cwd=eval_dir)
                summary_path = metrics_dir / "summary.json"
                if not summary_path.is_file():
                    run([
                        args.python, str(eval_dir / "evaluate.py"),
                        "--input_dir", str(image_dir), "--output_dir", str(metrics_dir),
                        "--eval_classifier_dir", str(classifier_dir),
                        "--unlearn", json_array(cumulative),
                        "--retain", json_array(retain_in_domain),
                        "--cross_retain", json_array(retain_cross_domain),
                    ], cwd=eval_dir)
                summary = json.loads(summary_path.read_text())
                row.update({"UA": summary.get("UA"), "IRA": summary.get("IRA"), "CRA": summary.get("CRA")})
                print(f"[{strategy}] thru step {record['step']} ({record['concept']}): UA={row['UA']} "
                      f"IRA={row['IRA']} CRA={row['CRA']} drift={row['cumulative_drift_relative']:.5f}", flush=True)
            rows.append(row)

        # 4) Cosine similarity between per-request update vectors.
        vectors = [torch.load(r["update_vector"]) for r in training_log]
        n = len(vectors)
        corr = torch.zeros(n, n)
        for i in range(n):
            for j in range(n):
                corr[i, j] = torch.dot(vectors[i], vectors[j]) / ((vectors[i].norm() * vectors[j].norm()) + 1e-8)
        off = [float(corr[i, j]) for i in range(n) for j in range(n) if i != j]
        corr_path = strategy_out / "update_vector_correlation.json"
        corr_path.write_text(json.dumps({
            "strategy": strategy, "domain": args.domain, "concepts": concepts,
            "cosine_similarity_matrix": corr.tolist(),
        }, indent=2) + "\n")

        ev = [r for r in rows if r["UA"] is not None]
        mean = lambda key: (sum(r[key] for r in ev) / len(ev)) if ev else None  # noqa: E731
        usage: dict[str, int] = {}
        for r in rows:
            usage[r["anchor"]] = usage.get(r["anchor"], 0) + 1
        strategy_results[strategy] = {
            "rows": rows,
            "anchor_usage": usage,
            "distinct_anchors": len(usage),
            "mean_UA_over_endpoints": mean("UA"), "mean_IRA_over_endpoints": mean("IRA"),
            "mean_CRA_over_endpoints": mean("CRA"),
            "final_UA": ev[-1]["UA"] if ev else None, "final_IRA": ev[-1]["IRA"] if ev else None,
            "final_CRA": ev[-1]["CRA"] if ev else None,
            "final_cumulative_drift_relative": rows[-1]["cumulative_drift_relative"],
            "total_updates_used": sum(r["updates_used"] or 0 for r in rows),
            "mean_offdiag_update_cosine": sum(off) / len(off),
            "correlation_matrix_file": str(corr_path),
        }

        # Write after every strategy so partial results are never lost.
        comparison_path = output_root / "anchor_strategy_comparison.json"
        comparison_path.write_text(json.dumps({
            "domain": args.domain, "seeds": args.seeds, "eval_endpoints": args.eval_endpoints,
            "strategies": args.strategies, "results": strategy_results,
        }, indent=2) + "\n")

    print(f"\nDONE. Full comparison: {output_root / 'anchor_strategy_comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
