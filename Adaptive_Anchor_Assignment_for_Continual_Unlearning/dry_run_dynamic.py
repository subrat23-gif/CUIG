#!/usr/bin/env python3
"""CPU-only dry run of the dynamic Adaptive anchor selector (no GPU, no training).

Simulates 12 sequential requests: each step picks an anchor with
anchor_assignment.dynamic_select_anchor from the CURRENT weights, then applies a
synthetic rank-1 update (target's k/v pushed toward the anchor's) so the next
step sees drifted weights and a realized-update history. Purpose: prove the
selection code path runs end-to-end for all concepts, before ~13 GPU hours.
"""
import argparse, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anchor_assignment as A


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", default="/home/dse_413/CUIG")
    p.add_argument("--domain", choices=["object", "style"], default="object")
    p.add_argument("--push", type=float, default=0.05, help="strength of the synthetic update")
    args = p.parse_args()

    repo = Path(args.repo_root)
    base = repo / "Checkpoints/Generators/UnlearnCanvas"
    from diffusers import UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    concepts = A.OBJECT_CONCEPTS if args.domain == "object" else A.STYLE_CONCEPTS
    candidates = A.build_candidate_pool(args.domain)
    tok = CLIPTokenizer.from_pretrained(str(base), subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(str(base), subfolder="text_encoder", torch_dtype=torch.float32).eval()
    unet = UNet2DConditionModel.from_pretrained(str(base), subfolder="unet", torch_dtype=torch.float32)
    kv = {k: v.clone() for k, v in A.load_kv_weights(unet.state_dict()).items()}
    del unet
    embeds = {n: A.pooled_text_embedding(A.prompt_for(args.domain, n), tok, te)
              for n in set(concepts) | set(candidates)}

    realized, counts, chosen = [], {}, {}
    for i, c in enumerate(concepts, 1):
        best, info = A.dynamic_select_anchor(c, embeds, candidates, kv, realized, counts)
        chosen[c] = best
        counts[best] = counts.get(best, 0) + 1
        e_t, e_a = embeds[c], embeds[best]
        dW = {}
        for k, W in kv.items():
            if W.shape[1] != e_t.shape[0]:
                continue
            dW[k] = args.push * torch.outer(W @ (e_a - e_t), e_t) / float(e_t @ e_t)
            kv[k] = W + dW[k]
        realized.append(A.kv_output(e_t, dW))
        sc = info["candidates"][best]
        print(f"{i:2d} {c:11s} -> {best:13s} score {sc['score']:+.3f} "
              f"(sem {sc['semantic_similarity']:+.3f} align {sc['drift_alignment']:+.3f} "
              f"cost {sc['relative_move_cost']:.3f} load {sc['load_penalty']})")
    print(f"\nDRY RUN OK: {len(chosen)} concepts, {len(set(chosen.values()))} distinct anchors, "
          f"max reuse {max(counts.values())}")


if __name__ == "__main__":
    main()
