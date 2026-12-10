#!/usr/bin/env python3
"""Adaptive Anchor Assignment for Continual Unlearning (Task 2).

Why this stage needs (almost) no GPU memory
--------------------------------------------
Anchor scoring never touches the diffusion UNet's forward/backward pass. The
paper's own Section 7.2 shows that a cross-attention anchor/target pair's
behaviour is governed by k = W_K E(c), v = W_V E(c) -- a frozen matrix-vector
product. We reuse that closed form as a cheap proxy for "what parameter-update
direction would this anchor choice induce", instead of actually fine-tuning on
every candidate. Concretely:

  signature(c) = concat_over_cross_attn_layers( W_K @ pooled_embed(c),
                                                 W_V @ pooled_embed(c) )

This needs only:
  - the frozen CLIP text encoder already shipped with the SD pipeline (~340MB
    fp16, and we only need one forward pass per concept name -- a handful of
    tokens, trivially cheap),
  - the base UNet's attn2.to_k / attn2.to_v weight matrices, which we load as
    a plain state_dict on CPU and discard everything else immediately.

No image is generated, no gradient is computed, nothing is placed on CUDA in
this file. On a 7GB-free budget this stage costs effectively 0MB of GPU
memory, so it can be run even while the other 7GB is occupied by something
else.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

# ---------------------------------------------------------------------------
# Domain vocab (mirrors task_1/threshold_sweep.py so concept names line up
# with the rest of the CUIG reproduction).
# ---------------------------------------------------------------------------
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

# Released repository's fixed shared-anchor grouping for objects
# (BashScripts/.../ConAbl.sh convention; reproduced from task_1's
# adaptive_ties_merge.py docstring + the paper's Figure 9 groupings).
SHARED_ANCHOR_OBJECT = {
    "Bears": "Horses", "Cats": "Horses", "Dogs": "Horses", "Rabbits": "Horses",
    "Birds": "Butterfly", "Fishes": "Butterfly", "Frogs": "Butterfly",
    "Jellyfish": "Flowers", "Sandwiches": "Flowers",
    "Statues": "Trees", "Towers": "Trees", "Waterfalls": "Trees",
}
# No released shared-style mapping is available in this bundle; we use one
# fixed retained style as the single shared anchor for every style target,
# which is the "map many targets to one anchor" extreme the task sheet asks
# us to compare against. Override via --shared-style-anchor if a different
# convention is required.
DEFAULT_SHARED_ANCHOR_STYLE = "Impressionism"

KEY_FILTER = ("attn2.to_k", "attn2.to_v")


# ---------------------------------------------------------------------------
# KV-signature computation (CPU only)
# ---------------------------------------------------------------------------
def load_kv_weights(unet_state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Keep only attn2.to_k / attn2.to_v weight matrices, discard the rest."""
    return {
        k: v.detach().to("cpu", dtype=torch.float32)
        for k, v in unet_state_dict.items()
        if any(f in k for f in KEY_FILTER) and k.endswith(".weight")
    }


@torch.no_grad()
def pooled_text_embedding(prompt: str, tokenizer, text_encoder) -> torch.Tensor:
    """Mean-pooled (over non-padding tokens) last_hidden_state for one prompt."""
    device = next(text_encoder.parameters()).device
    tokens = tokenizer(
        prompt, padding="max_length", truncation=True,
        max_length=tokenizer.model_max_length, return_tensors="pt",
    ).to(device)
    out = text_encoder(**tokens).last_hidden_state.float()  # (1, L, D)
    mask = tokens["attention_mask"].unsqueeze(-1).float()
    pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return pooled.squeeze(0).cpu()  # (D,)


@torch.no_grad()
def kv_signature(embed: torch.Tensor, kv_weights: dict[str, torch.Tensor]) -> torch.Tensor:
    """Concatenate W_K @ embed and W_V @ embed across all cross-attn layers."""
    pieces = []
    for key in sorted(kv_weights):
        w = kv_weights[key]  # (out_dim, in_dim)
        if w.shape[1] != embed.shape[0]:
            continue
        pieces.append(w @ embed)
    if not pieces:
        raise RuntimeError("No compatible attn2.to_k/to_v weights found for signature computation.")
    sig = torch.cat(pieces)
    return sig / (sig.norm() + 1e-8)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(a, b) / ((a.norm() * b.norm()) + 1e-8))


def prompt_for(domain: str, concept_name: str) -> str:
    name = concept_name.replace("_", " ")
    return f"an image in {name} style." if domain == "style" else f"a photo of a {name}."


def build_candidate_pool(domain: str) -> list[str]:
    """Only ever-retained concepts are eligible anchors -- never another
    target that will itself be unlearned later in the sequence, since that
    anchor's generative capability would then be ablated out from under it."""
    return RETAIN_OBJECTS if domain == "object" else RETAIN_STYLES


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------
def strategy_shared(concepts: list[str], domain: str, shared_style_anchor: str) -> dict[str, str]:
    if domain == "object":
        return dict(SHARED_ANCHOR_OBJECT)
    return {c: shared_style_anchor for c in concepts}


def strategy_independent(
    concepts: list[str], signatures: dict[str, torch.Tensor], candidates: list[str],
) -> dict[str, str]:
    """Independent anchors: every target gets its OWN anchor, spread as evenly
    as the candidate pool allows (each anchor used at most ceil(N/|pool|)
    times: 2 for the 12-target/8-anchor object pool, 1 for the 12/12 style
    pool). The best matching on semantic similarity is found with the
    Hungarian algorithm, so the result does not depend on request order.
    (The previous version took a plain per-target argmax, which piled five
    targets onto 'Horses' -- more concentrated than Shared.)"""
    import math
    cap = math.ceil(len(concepts) / len(candidates))
    cols = [cand for cand in candidates for _ in range(cap)]
    sim = [[cosine(signatures[c], signatures[cand]) for cand in cols] for c in concepts]
    try:
        from scipy.optimize import linear_sum_assignment
        rows, picks = linear_sum_assignment([[-v for v in r] for r in sim])
        return {concepts[r]: cols[c] for r, c in zip(rows, picks)}
    except ImportError:  # greedy fallback
        used = {cand: 0 for cand in candidates}
        out: dict[str, str] = {}
        pairs = sorted(((sim[i][j], i, cols[j]) for i in range(len(concepts)) for j in range(len(cols))),
                       reverse=True)
        for _, i, cand in pairs:
            if concepts[i] not in out and used[cand] < cap:
                out[concepts[i]] = cand
                used[cand] += 1
        return out


def strategy_adaptive(
    concepts: list[str],
    signatures: dict[str, torch.Tensor],
    candidates: list[str],
    w_sem: float = 1.0,
    w_align: float = 1.0,
    w_load: float = 0.3,
    sem_floor: float = 0.05,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Select an anchor per incoming request, online, using:
      sem   = similarity(target, candidate)         -- plausibility as a superset
      align = cos(candidate - target, running mean of prior update directions)
              -- rewards concentrating drift into a shared subspace, which is
              exactly the mechanism the paper's Model-Merge / Figure-9 findings
              show keeps cumulative drift low
      load  = (# targets already assigned to this candidate) penalty
              -- stops the adaptive rule degenerating into "always pick the
              single best anchor", which would just recreate the Shared
              baseline and over-stress that one anchor's own fidelity
    Rejects any candidate below `sem_floor` so ConAbl's own correctness
    requirement (anchor must be a believable superset of the target) is
    never violated purely to chase drift alignment.
    """
    assignment: dict[str, str] = {}
    trace: dict[str, Any] = {}
    assignment_counts: dict[str, int] = {c: 0 for c in candidates}
    prior_directions: list[torch.Tensor] = []

    for c in concepts:
        target_sig = signatures[c]
        running_mean = (
            torch.stack(prior_directions).mean(dim=0) if prior_directions else None
        )
        best, best_score, best_detail = None, -1e18, None
        for cand in candidates:
            sem = cosine(target_sig, signatures[cand])
            if sem < sem_floor:
                continue
            direction = signatures[cand] - target_sig
            align = cosine(direction, running_mean) if running_mean is not None else 0.0
            load_penalty = assignment_counts[cand]
            score = w_sem * sem + w_align * align - w_load * load_penalty
            if score > best_score:
                best_score = score
                best = cand
                best_detail = {"semantic_similarity": sem, "drift_alignment": align,
                                "load_penalty": load_penalty, "score": score}
        if best is None:
            # Nothing cleared the plausibility floor -- fall back to pure
            # nearest neighbour rather than leaving the target unassigned.
            best = max(candidates, key=lambda cand: cosine(target_sig, signatures[cand]))
            best_detail = {"semantic_similarity": cosine(target_sig, signatures[best]),
                            "drift_alignment": None, "load_penalty": assignment_counts[best],
                            "score": None, "fallback": True}
        assignment[c] = best
        assignment_counts[best] += 1
        prior_directions.append(signatures[best] - target_sig)
        trace[c] = best_detail
    return assignment, trace


# ---------------------------------------------------------------------------
# DYNAMIC selection (called by the trainer, one request at a time)
# ---------------------------------------------------------------------------
@torch.no_grad()
def kv_output(embed: torch.Tensor, kv_weights: dict[str, torch.Tensor]) -> torch.Tensor:
    """Un-normalised concat of W_K e and W_V e over cross-attn layers, using
    whatever weights are passed in (base OR the live, already-drifted ones)."""
    return torch.cat([kv_weights[k] @ embed for k in sorted(kv_weights)
                      if kv_weights[k].shape[1] == embed.shape[0]])


@torch.no_grad()
def dynamic_select_anchor(
    target: str,
    embeds: dict[str, torch.Tensor],
    candidates: list[str],
    current_kv: dict[str, torch.Tensor],
    realized_updates: list[torch.Tensor],
    assignment_counts: dict[str, int],
    w_sem: float = 1.0, w_align: float = 1.0, w_cost: float = 1.0,
    w_load: float = 0.3, sem_floor: float = 0.05,
) -> tuple[str, dict[str, Any]]:
    """Choose the anchor for the INCOMING request from the model's CURRENT
    state (called by the trainer immediately before each unlearning step).

      sem   = cos(W e_target, W e_cand)            -- believable superset
      move  = W_cur (e_cand - e_target)            -- how far ConAbl must push the
                                                      target's k/v given the weights
                                                      AFTER all earlier requests
      cost  = ||move|| / ||W_cur e_target||        -- relative drift this choice needs
      align = cos(move, mean of REALIZED earlier   -- reuse the subspace earlier
              updates dW_j e_{t_j})                   requests already moved
      load  = # earlier targets already on cand    -- stops collapse to one anchor
      score = w_sem*sem + w_align*align - w_cost*cost - w_load*load
    Candidates with sem < sem_floor are rejected.
    """
    t_out = kv_output(embeds[target], current_kv)
    t_norm = float(t_out.norm()) + 1e-8
    mean_real = torch.stack(realized_updates).mean(dim=0) if realized_updates else None
    scored = {}
    for cand in candidates:
        c_out = kv_output(embeds[cand], current_kv)
        sem = cosine(t_out, c_out)
        move = c_out - t_out
        cost = float(move.norm()) / t_norm
        align = cosine(move, mean_real) if mean_real is not None else 0.0
        load = assignment_counts.get(cand, 0)
        score = w_sem * sem + w_align * align - w_cost * cost - w_load * load
        scored[cand] = {"semantic_similarity": sem, "drift_alignment": align,
                        "relative_move_cost": cost, "load_penalty": load, "score": score}
    ok = {c: d for c, d in scored.items() if d["semantic_similarity"] >= sem_floor} or scored
    best = max(ok, key=lambda c: ok[c]["score"])
    return best, {"chosen": best, "candidates": scored}


# ---------------------------------------------------------------------------
# CLI: compute signatures once, emit all three strategy assignment files
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", default="/home/dse_413/CUIG")
    p.add_argument("--base-model-dir", default=None)
    p.add_argument("--domain", choices=["object", "style"], required=True)
    p.add_argument("--output-root", default="/home/dse_413/cuig_outputs/AdaptiveAnchor")
    p.add_argument("--shared-style-anchor", default=DEFAULT_SHARED_ANCHOR_STYLE)
    p.add_argument("--w-sem", type=float, default=1.0)
    p.add_argument("--w-align", type=float, default=1.0)
    p.add_argument("--w-load", type=float, default=0.3)
    p.add_argument("--sem-floor", type=float, default=0.05)
    p.add_argument("--device", default="cpu",
                    help="Device for the one-off CLIP text-encoder forward pass. "
                         "'cpu' keeps this stage at ~0MB GPU memory; use 'cuda:0' "
                         "only if CPU inference is inconveniently slow.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo = Path(args.repo_root).resolve()
    base_model_dir = Path(args.base_model_dir or repo / "Checkpoints/Generators/UnlearnCanvas").resolve()
    if not (base_model_dir / "model_index.json").is_file():
        raise FileNotFoundError(f"Missing base model: {base_model_dir}")

    concepts = OBJECT_CONCEPTS if args.domain == "object" else STYLE_CONCEPTS
    candidates = build_candidate_pool(args.domain)
    all_names = concepts + candidates

    # Load only what we need, then free it immediately.
    from diffusers import UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    print(f"Loading tokenizer/text_encoder from {base_model_dir} (device={args.device})")
    tokenizer = CLIPTokenizer.from_pretrained(str(base_model_dir), subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        str(base_model_dir), subfolder="text_encoder", torch_dtype=torch.float32,
    ).to(args.device).eval()

    print(f"Loading UNet attn2.to_k/to_v weights from {base_model_dir}")
    unet = UNet2DConditionModel.from_pretrained(str(base_model_dir), subfolder="unet", torch_dtype=torch.float32)
    kv_weights = load_kv_weights(unet.state_dict())
    del unet  # full UNet no longer needed -- drop ~3.4GB fp32 immediately

    signatures: dict[str, torch.Tensor] = {}
    for name in all_names:
        prompt = prompt_for(args.domain, name)
        embed = pooled_text_embedding(prompt, tokenizer, text_encoder)
        signatures[name] = kv_signature(embed, kv_weights)
    del text_encoder, tokenizer, kv_weights
    if args.device != "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    shared = strategy_shared(concepts, args.domain, args.shared_style_anchor)
    independent = strategy_independent(concepts, signatures, candidates)
    adaptive, trace = strategy_adaptive(
        concepts, signatures, candidates,
        w_sem=args.w_sem, w_align=args.w_align, w_load=args.w_load, sem_floor=args.sem_floor,
    )

    out_dir = Path(args.output_root).resolve() / args.domain.capitalize()
    out_dir.mkdir(parents=True, exist_ok=True)
    for strategy_name, assignment in [("Shared", shared), ("Independent", independent), ("AdaptiveStatic", adaptive)]:
        payload = {
            "domain": args.domain,
            "strategy": strategy_name,
            "concept_order": concepts,
            "assignment": assignment,
            "candidate_pool": candidates,
        }
        if strategy_name == "AdaptiveStatic":
            payload["selection_trace"] = trace
            payload["weights"] = {"w_sem": args.w_sem, "w_align": args.w_align,
                                   "w_load": args.w_load, "sem_floor": args.sem_floor}
        path = out_dir / f"{strategy_name.lower()}_anchor_assignment.json"
        path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[{strategy_name}] wrote {path}")
        for c in concepts:
            print(f"    {c:12s} -> {assignment[c]}")


if __name__ == "__main__":
    main()
