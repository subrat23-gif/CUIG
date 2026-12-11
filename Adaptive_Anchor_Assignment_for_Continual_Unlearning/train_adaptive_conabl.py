#!/usr/bin/env python3
"""Sequential ConAbl training driven by a per-concept anchor assignment.

GPU memory budget (target: fits in ~5-6GB, leaving headroom inside a 7GB-free
budget on a card where 7GB is already occupied by something else):

  - UNet + VAE + text_encoder loaded in fp16                 (~2.0 GB)
  - attention slicing ("max") + VAE slicing                   (cuts activation
                                                                 memory further)
  - xformers memory-efficient attention if available           (cuts it again;
                                                                 silently skipped
                                                                 if not installed)
  - UNet gradient checkpointing                                (trades compute
                                                                 for activation
                                                                 memory -- this
                                                                 is the single
                                                                 biggest lever
                                                                 here, since we
                                                                 backprop through
                                                                 the whole UNet
                                                                 even though only
                                                                 attn2.to_k/to_v
                                                                 receive gradients)
  - only attn2.to_k / attn2.to_v require_grad=True             (optimizer state
                                                                 is then a few MB,
                                                                 not hundreds)
  - batch_size=1 with optional --grad-accum-steps               (no per-step
                                                                 activation cost
                                                                 increase)
  - the "anchor" branch of the loss uses the SAME network instance with
    .detach() (ConAbl's "stopgrad"), never a second copy of the UNet
  - VAE/text-encoder always run under torch.no_grad()
  - aggressive del + torch.cuda.empty_cache() + gc.collect() between concepts

This reproduces ConAbl's *model-based* objective (Kumari et al. 2023, Eq. 5):
  L = E[ || Phi(x_t, c_anchor, t).stopgrad() - Phi(x_t, c_target, t) ||^2 ]
plus the prior-preservation regularizer on (anchor image, anchor prompt)
pairs. x_t is obtained by forward-diffusing real anchor images, which are
read from anchor_datasets/<domain>/<Anchor>/images/*.jpg if present (matching
the repository's own convention -- see the .anchor_generation.lock file next
to the Flowers anchor set), and generated once + cached there otherwise.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anchor_assignment as A  # noqa: E402

KEY_FILTER = ("attn2.to_k", "attn2.to_v")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", default="/home/dse_413/CUIG")
    p.add_argument("--base-model-dir", default=None)
    p.add_argument("--anchor-assignment", required=True,
                    help="Path to a {shared,independent,adaptive}_anchor_assignment.json "
                         "from anchor_assignment.py")
    p.add_argument("--domain", choices=["object", "style"], required=True)
    p.add_argument("--anchor-dataset-root", default=None)
    p.add_argument("--output-root", required=True,
                    help="Where this strategy's sequential checkpoints/logs are written")
    p.add_argument("--num-anchor-images", type=int, default=24,
                    help="How many real/cached anchor images to diffuse-train on per "
                         "concept. ConAbl's paper uses ~1000; we use far fewer by default "
                         "to keep each step's generation+training pass fast and light on "
                         "a constrained GPU. Raise this if quality matters more than speed.")
    p.add_argument("--steps-per-concept", type=int, default=400,
                    help="Training steps for this concept's ConAbl update. 400 matches "
                         "the first-concept sequential step count reported in the paper's "
                         "Appendix D Table 1.")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum-steps", type=int, default=1,
                    help="Effective batch = batch_size * grad_accum_steps, at the "
                         "per-step activation memory cost of batch_size alone.")
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--prior-loss-weight", type=float, default=1.0)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--guidance-scale", type=float, default=9.0)
    p.add_argument("--num-inference-steps", type=int, default=50,
                    help="Only used when caching fresh anchor images; kept lower than "
                         "the 100-step eval protocol since these images are training "
                         "targets, not reported metrics.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-xformers", action="store_true")
    p.add_argument("--dynamic-adaptive", action="store_true",
                    help="Choose each request's anchor INSIDE the training loop from the "
                         "model's current (already-drifted) weights instead of reading a "
                         "precomputed assignment. Strategy is then logged as 'Adaptive'.")
    p.add_argument("--w-sem", type=float, default=1.0)
    p.add_argument("--w-align", type=float, default=1.0)
    p.add_argument("--w-cost", type=float, default=1.0)
    p.add_argument("--w-load", type=float, default=0.3)
    p.add_argument("--sem-floor", type=float, default=0.05)
    p.add_argument("--amp-dtype", choices=["bf16", "fp16"], default="bf16",
                    help="Autocast dtype. The trainable attn2.to_k/to_v weights are kept in "
                         "fp32 either way (fp16 weights + AdamW at lr 2e-6 underflow to NaN, "
                         "which is what broke the first run).")
    p.add_argument("--resume", action="store_true",
                    help="Continue from the last finite checkpoint in --output-root.")
    p.add_argument("--smoke-steps", type=int, default=0,
                    help="Run only this many iterations on the first concept, print loss/grad "
                         "health, save nothing, exit. Use before a long run.")
    p.add_argument("--early-stop", action="store_true",
                    help="Train each concept until its target UA >= --ua-threshold (checked every "
                         "--ua-check-interval updates) or --steps-per-concept is reached, as in the "
                         "repo's own ConAbl trainer.")
    p.add_argument("--ua-check-interval", type=int, default=100)
    p.add_argument("--ua-patience", type=int, default=0,
                    help="Stop a concept when its best UA has not improved for this many updates (0 = off).")
    p.add_argument("--ua-threshold", type=float, default=99.0)
    p.add_argument("--ua-seeds", type=int, nargs="+", default=[188])
    p.add_argument("--ua-infer-steps", type=int, default=50)
    p.add_argument("--classifier-dir", default=None)
    return p.parse_args()


def prompt_for(domain: str, concept_name: str) -> str:
    name = concept_name.replace("_", " ")
    return f"an image in {name} style." if domain == "style" else f"a photo of a {name}."


def unwrap_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "unet" in obj:
        obj = obj["unet"]
    return {k: v.detach().cpu().float() for k, v in obj.items() if isinstance(v, torch.Tensor)}


def trainable_keys(state_dict: dict[str, torch.Tensor]) -> list[str]:
    return [k for k in state_dict if any(f in k for f in KEY_FILTER)]


@torch.no_grad()
def ensure_anchor_images(pipe, domain: str, anchor: str, root: Path, n: int,
                          resolution: int, steps: int, guidance: float, seed: int) -> list[Path]:
    """Reuse cached anchor images if enough exist; otherwise generate `n` more
    with the frozen base pipeline and cache them (mirrors the repo's
    .anchor_generation.lock convention so concurrent jobs do not race)."""
    img_dir = root / domain / anchor / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(img_dir.glob("*.jpg"))
    if len(existing) >= n:
        return existing[:n]

    lock_path = root / domain / anchor / ".anchor_generation.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        # Another job is (or recently was) generating this anchor's images;
        # use whatever already landed rather than racing a second generation.
        existing = sorted(img_dir.glob("*.jpg"))
        if existing:
            return existing
    lock_path.touch()
    try:
        prompt = prompt_for(domain, anchor)
        need = n - len(existing)
        print(f"  Caching {need} anchor images for '{anchor}' -> {img_dir}")
        gen = torch.Generator(device=pipe.device).manual_seed(seed)
        for i in range(need):
            with torch.autocast("cuda", dtype=torch.float16):
                image = pipe(
                    prompt, height=resolution, width=resolution,
                    num_inference_steps=steps, guidance_scale=guidance, generator=gen,
                ).images[0]
            image.save(img_dir / f"cached_{len(existing) + i:04d}.jpg", quality=92)
    finally:
        lock_path.unlink(missing_ok=True)
    return sorted(img_dir.glob("*.jpg"))[:n]


def load_image_tensor(path: Path, resolution: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((resolution, resolution), Image.BICUBIC)
    arr = torch.from_numpy(__import__("numpy").array(img)).float() / 127.5 - 1.0
    return arr.permute(2, 0, 1)  # (3, H, W)


@torch.no_grad()
def measure_target_ua(pipe, args, repo: Path, concept: str, check_dir: Path) -> float:
    """Cheap UA check: sample ONLY the target concept (x the 12 retained styles/objects
    of the other axis), classify with the repo's classifier, UA = 100 - accuracy."""
    import shutil
    sys.path.insert(0, str(repo))
    from Evaluation.UnlearnCanvas.sample import generate_unlearncanvas_images
    from Evaluation.UnlearnCanvas.evaluate import evaluate_unlearncanvas
    classifier_dir = Path(args.classifier_dir or repo / "Checkpoints/Classifiers/UnlearnCanvas")
    if args.domain == "object":
        objects_subset, styles_subset = [concept], list(A.RETAIN_STYLES)
    else:
        objects_subset, styles_subset = list(A.RETAIN_OBJECTS), [concept]
    img_dir, met_dir = check_dir / "images", check_dir / "metrics"
    was_training = pipe.unet.training
    pipe.unet.eval()
    try:
        with torch.autocast("cuda", dtype=torch.float16):
            generate_unlearncanvas_images(
                pipe=pipe, output_dir=str(img_dir), styles_subset=styles_subset,
                objects_subset=objects_subset, seeds=tuple(args.ua_seeds), resolution=512,
                num_inference_steps=args.ua_infer_steps, guidance_scale=9.0)
        out = evaluate_unlearncanvas(
            input_dir=str(img_dir), output_dir=str(met_dir), eval_classifier_dir=str(classifier_dir),
            device=args.device, seed_list=tuple(args.ua_seeds), unlearn=None, retain=None,
            cross_retain=None, styles_available_subset=styles_subset,
            objects_available_subset=objects_subset, is_style_unlearn=None)
        res = out["results_object" if args.domain == "object" else "results_style"]
        ua = 100.0 - float(res["acc"][concept])
    finally:
        if was_training:
            pipe.unet.train()
        shutil.rmtree(img_dir, ignore_errors=True)
        torch.cuda.empty_cache()
        gc.collect()
    return ua


def kv_weights_cpu(unet) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().float() for k, v in unet.state_dict().items()
            if any(f in k for f in KEY_FILTER) and k.endswith(".weight")}


def main() -> None:
    args = parse_args()
    repo = Path(args.repo_root).resolve()
    base_model_dir = Path(args.base_model_dir or repo / "Checkpoints/Generators/UnlearnCanvas").resolve()
    anchor_root = Path(args.anchor_dataset_root or repo / "UnlearningMethods/ConAbl/anchor_datasets").resolve()
    output_root = Path(args.output_root).resolve()
    if args.smoke_steps:
        output_root = output_root / "_smoke"
    output_root.mkdir(parents=True, exist_ok=True)

    payload = json.loads(Path(args.anchor_assignment).resolve().read_text())
    if payload["domain"] != args.domain:
        raise ValueError(f"Assignment domain={payload['domain']} != --domain {args.domain}")
    concept_order: list[str] = payload["concept_order"]
    assignment: dict[str, str] = payload["assignment"]
    candidates: list[str] = payload.get("candidate_pool") or A.build_candidate_pool(args.domain)
    strategy = "Adaptive" if args.dynamic_adaptive else payload["strategy"]
    steps_per_concept = args.steps_per_concept
    if steps_per_concept <= 0 and not args.early_stop:
        raise SystemExit('--steps-per-concept 0 (no cap) requires --early-stop')
    if args.smoke_steps:
        concept_order, steps_per_concept = concept_order[:1], args.smoke_steps

    from diffusers import DDPMScheduler, StableDiffusionPipeline

    print(f"[{strategy}] Loading base pipeline from {base_model_dir} (fp16 weights, fp32 trainable k/v, "
          f"autocast={args.amp_dtype}, device={args.device})", flush=True)
    pipe = StableDiffusionPipeline.from_pretrained(str(base_model_dir), torch_dtype=torch.float16)
    pipe = pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)
    pipe.safety_checker = None
    pipe.unet.enable_gradient_checkpointing()
    pipe.enable_attention_slicing("max")
    try:
        pipe.enable_vae_slicing()
    except AttributeError:
        pass
    if not args.no_xformers:
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("  xformers memory-efficient attention: ON")
        except Exception as exc:  # pragma: no cover - environment dependent
            print(f"  xformers unavailable ({exc}); continuing without it")

    noise_scheduler = DDPMScheduler.from_pretrained(str(base_model_dir), subfolder="scheduler")
    vae, text_encoder, unet, tokenizer = pipe.vae, pipe.text_encoder, pipe.unet, pipe.tokenizer
    vae.eval().requires_grad_(False)
    text_encoder.eval().requires_grad_(False)

    # fp32 master copies of ONLY the trainable tensors (the NaN fix).
    unet.requires_grad_(False)
    for name, param in unet.named_parameters():
        if any(f in name for f in KEY_FILTER):
            param.data = param.data.float()
            param.requires_grad_(True)
    trainable_params = [p for n, p in unet.named_parameters() if any(f in n for f in KEY_FILTER)]
    print(f"  trainable tensors: {len(trainable_params)} "
          f"({sum(p.numel() for p in trainable_params) / 1e6:.1f}M params, fp32)")

    base_kv = {k: v.detach().cpu().float() for k, v in unet.state_dict().items()
               if any(f in k for f in KEY_FILTER)}
    base_l2 = sum(float((v ** 2).sum()) for v in base_kv.values()) ** 0.5

    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    device_type = "cuda" if str(args.device).startswith("cuda") else "cpu"

    # ---- anchor images (generated ONCE from the untouched base weights) ----
    needed = sorted(set(candidates) if args.dynamic_adaptive else {assignment[c] for c in concept_order})
    unet.eval()
    anchor_images_by_name = {
        a: ensure_anchor_images(pipe, args.domain, a, anchor_root, args.num_anchor_images,
                                args.resolution, args.num_inference_steps, args.guidance_scale, args.seed)
        for a in needed
    }

    # ---- pooled text embeddings for dynamic selection ----------------------
    embeds: dict[str, torch.Tensor] = {}
    if args.dynamic_adaptive:
        for name in set(concept_order) | set(candidates):
            embeds[name] = A.pooled_text_embedding(prompt_for(args.domain, name), tokenizer, text_encoder)

    # ---- resume ------------------------------------------------------------
    log_path = output_root / "training_log.json"
    cumulative_log: list[dict[str, Any]] = []
    prev_state_cpu: dict[str, torch.Tensor] | None = None
    realized_updates: list[torch.Tensor] = []
    assignment_counts: dict[str, int] = {}
    if args.resume and log_path.is_file() and not args.smoke_steps:
        for rec in json.loads(log_path.read_text()):
            fl = rec.get("final_loss")
            if fl is None or not math.isfinite(fl) or not Path(rec["checkpoint"]).is_file():
                break
            cumulative_log.append(rec)
        if cumulative_log:
            prev_state_cpu = unwrap_checkpoint(Path(cumulative_log[-1]["checkpoint"]))
            for rec in cumulative_log:
                assignment_counts[rec["anchor"]] = assignment_counts.get(rec["anchor"], 0) + 1
                rp = Path(rec["checkpoint"]).parent / "realized.pt"
                if rp.is_file():
                    realized_updates.append(torch.load(rp, map_location="cpu"))
            print(f"  RESUME: {len(cumulative_log)} finished steps found; continuing at step "
                  f"{len(cumulative_log) + 1}", flush=True)

    ua_enabled = bool(args.early_stop) and not args.smoke_steps
    for step_idx, concept in enumerate(concept_order, start=1):
        if step_idx <= len(cumulative_log):
            continue
        if prev_state_cpu is not None:
            unet.load_state_dict(prev_state_cpu, strict=False)

        selection = None
        if args.dynamic_adaptive:
            anchor, selection = A.dynamic_select_anchor(
                concept, embeds, candidates, kv_weights_cpu(unet), realized_updates, assignment_counts,
                w_sem=args.w_sem, w_align=args.w_align, w_cost=args.w_cost,
                w_load=args.w_load, sem_floor=args.sem_floor,
            )
        else:
            anchor = assignment[concept]
        assignment_counts[anchor] = assignment_counts.get(anchor, 0) + 1
        print(f"\n=== [{strategy}] step {step_idx}/{len(concept_order)}: unlearn '{concept}' -> anchor '{anchor}' ===",
              flush=True)

        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0)
        scaler = torch.cuda.amp.GradScaler(enabled=(args.amp_dtype == "fp16" and device_type == "cuda"))

        anchor_images = anchor_images_by_name.get(anchor) or ensure_anchor_images(
            pipe, args.domain, anchor, anchor_root, args.num_anchor_images,
            args.resolution, args.num_inference_steps, args.guidance_scale, args.seed)
        anchor_prompt = prompt_for(args.domain, anchor)
        target_prompt = prompt_for(args.domain, concept)
        anchor_tokens = tokenizer(anchor_prompt, padding="max_length", truncation=True,
                                  max_length=tokenizer.model_max_length, return_tensors="pt").input_ids.to(args.device)
        target_tokens = tokenizer(target_prompt, padding="max_length", truncation=True,
                                  max_length=tokenizer.model_max_length, return_tensors="pt").input_ids.to(args.device)
        with torch.no_grad():
            anchor_embed = text_encoder(anchor_tokens)[0]
            target_embed = text_encoder(target_tokens)[0]

        gen = torch.Generator(device="cpu").manual_seed(args.seed + step_idx)
        unet.train()
        running_loss, good_iters, bad_streak, checked_grads = 0.0, 0, 0, False
        updates, last_check_at, ua_history, early_stopped = 0, 0, [], False
        best_ua, best_at, stalled = -1.0, 0, False
        concept_check_dir = output_root / f"step{step_idx:02d}_{concept}" / "ua_checks"

        def ua_check() -> float | None:
            nonlocal ua_enabled, last_check_at
            last_check_at = updates
            try:
                ua = measure_target_ua(pipe, args, repo, concept, concept_check_dir / f"u{updates}")
            except Exception as exc:  # never lose the run because the check broke
                print(f"    WARNING UA check failed ({type(exc).__name__}: {exc}); early stopping disabled, "
                      f"training to the cap", flush=True)
                if steps_per_concept <= 0:
                    raise RuntimeError('UA check failed and there is no cap: refusing to train forever') from exc
                ua_enabled = False
                return None
            ua_history.append([updates, ua])
            print(f"    UA check @ {updates} updates: {ua:.2f}% (threshold {args.ua_threshold})", flush=True)
            return ua
        optimizer.zero_grad(set_to_none=True)
        for it in (itertools.count() if steps_per_concept <= 0 else range(steps_per_concept)):
            idx = torch.randint(0, len(anchor_images), (args.batch_size,), generator=gen)
            batch = torch.stack([load_image_tensor(anchor_images[i], args.resolution) for i in idx])
            batch = batch.to(args.device, dtype=torch.float16)

            with torch.no_grad():
                latents = vae.encode(batch).latent_dist.sample() * vae.config.scaling_factor
            if not torch.isfinite(latents).all():
                raise RuntimeError("VAE latents are non-finite (VAE fp16 overflow?). Re-run with the VAE in fp32.")
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                      (latents.shape[0],), device=args.device).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            # Reentrant gradient checkpointing drops the graph unless an input requires grad.
            noisy_latents = noisy_latents.detach().requires_grad_(True)

            with torch.autocast(device_type, dtype=amp_dtype, cache_enabled=False):
                with torch.no_grad():
                    anchor_pred = unet(noisy_latents, timesteps, anchor_embed.expand(latents.shape[0], -1, -1)).sample
                target_pred = unet(noisy_latents, timesteps, target_embed.expand(latents.shape[0], -1, -1)).sample
                anchor_pred_grad = unet(noisy_latents, timesteps, anchor_embed.expand(latents.shape[0], -1, -1)).sample
            ablation_loss = F.mse_loss(target_pred.float(), anchor_pred.float())
            prior_loss = F.mse_loss(anchor_pred_grad.float(), noise.float())
            loss = (ablation_loss + args.prior_loss_weight * prior_loss) / args.grad_accum_steps

            if not torch.isfinite(loss):
                bad_streak += 1
                optimizer.zero_grad(set_to_none=True)
                print(f"    WARNING non-finite loss at iter {it + 1} (streak {bad_streak})", flush=True)
                if bad_streak >= 20:
                    raise RuntimeError("20 consecutive non-finite losses - aborting instead of saving NaN weights.")
                continue
            bad_streak = 0
            scaler.scale(loss).backward()
            if not checked_grads:
                if not any(p.grad is not None for p in trainable_params):
                    raise RuntimeError("No gradients reached attn2.to_k/to_v (gradient checkpointing with "
                                       "non-differentiable inputs?). Run with checkpointing disabled to debug.")
                checked_grads = True
            running_loss += loss.item() * args.grad_accum_steps
            good_iters += 1

            if (it + 1) % args.grad_accum_steps == 0 or (it + 1) == steps_per_concept:
                scaler.unscale_(optimizer)
                gnorm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                if torch.isfinite(gnorm):
                    scaler.step(optimizer)
                else:
                    print(f"    WARNING non-finite grad norm at iter {it + 1}; update skipped", flush=True)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                if ua_enabled and updates % args.ua_check_interval == 0:
                    ua = ua_check()
                    if ua is not None and ua > best_ua:
                        best_ua, best_at = ua, updates
                    elif ua is not None and args.ua_patience and updates - best_at >= args.ua_patience:
                        stalled = True
                        print(f"    UA stalled (best {best_ua:.2f}% @ {best_at}); stop after {updates} updates", flush=True)
                        break
                    if ua is not None and ua >= args.ua_threshold:
                        early_stopped = True
                        print(f"    reached UA >= {args.ua_threshold} -> stop after {updates} updates", flush=True)
                        break
            show = args.smoke_steps and (it < 8)
            if show or (it + 1) % (100 if steps_per_concept <= 0 else max(1, steps_per_concept // 5)) == 0:
                print(f"    step {it + 1}/{steps_per_concept}  loss={running_loss / max(1, good_iters):.5f}", flush=True)

        unet.eval()
        if ua_enabled and last_check_at != updates:   # log the UA the concept actually ended at
            ua_check()
        del optimizer, scaler
        torch.cuda.empty_cache()
        gc.collect()

        if good_iters == 0:
            raise RuntimeError("Every iteration was non-finite; nothing to save.")
        final_loss = running_loss / good_iters
        if args.smoke_steps:
            print(f"\nSMOKE TEST PASSED: {good_iters}/{steps_per_concept} finite iterations, "
                  f"mean loss {final_loss:.5f}. Safe to launch the full run.", flush=True)
            return

        new_state_cpu = {k: v.detach().cpu().float() for k, v in unet.state_dict().items()
                         if any(f in k for f in KEY_FILTER)}
        for k, v in new_state_cpu.items():
            if not torch.isfinite(v).all():
                raise RuntimeError(f"Non-finite weights in {k} after step {step_idx}; refusing to save.")

        concept_dir = output_root / f"step{step_idx:02d}_{concept}"
        concept_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"unet": new_state_cpu}, concept_dir / "delta.bin")

        drift_l2 = sum(float(((new_state_cpu[k] - base_kv[k]) ** 2).sum()) for k in base_kv) ** 0.5
        ref = prev_state_cpu if prev_state_cpu is not None else base_kv
        step_update_l2 = sum(float(((new_state_cpu[k] - ref[k]) ** 2).sum()) for k in base_kv) ** 0.5
        update_vec = torch.cat([(new_state_cpu[k] - ref[k]).flatten() for k in sorted(base_kv)])
        torch.save(update_vec, concept_dir / "update_vector.pt")

        if args.dynamic_adaptive:  # realized update, expressed in the same k/v-output space as the selector
            dW = {k: new_state_cpu[k] - ref[k] for k in base_kv if k.endswith(".weight")}
            realized = A.kv_output(embeds[concept], dW)
            realized_updates.append(realized)
            torch.save(realized, concept_dir / "realized.pt")

        record = {
            "strategy": strategy, "domain": args.domain, "step": step_idx,
            "concept": concept, "anchor": anchor,
            "cumulative_drift_l2": drift_l2,
            "cumulative_drift_relative": drift_l2 / base_l2 if base_l2 else None,
            "step_update_l2": step_update_l2,
            "final_loss": final_loss,
            "updates_used": updates, "early_stopped": early_stopped, "stalled": stalled, "ua_history": ua_history,
            "checkpoint": str(concept_dir / "delta.bin"),
            "update_vector": str(concept_dir / "update_vector.pt"),
        }
        if selection is not None:
            record["selection"] = selection
        cumulative_log.append(record)
        log_path.write_text(json.dumps(cumulative_log, indent=2) + "\n")
        print(f"  loss {final_loss:.5f} | cumulative relative L2 drift: {record['cumulative_drift_relative']:.5f}", flush=True)

        prev_state_cpu = new_state_cpu
        torch.cuda.empty_cache()
        gc.collect()

    print(f"\n[{strategy}] DONE. Per-step checkpoints + drift/update log in {output_root}", flush=True)


if __name__ == "__main__":
    main()
