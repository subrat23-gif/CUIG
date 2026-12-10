# Task 2 v2 — Adaptive Anchor Assignment (changes vs. first version)

1. **NaN fix.** First run produced NaN loss/weights at step 1 (fp16 weights + AdamW at lr 2e-6).
   Now: trainable attn2.to_k/to_v are fp32 master weights, forward under bf16 autocast, weight_decay=0,
   finite-loss / finite-grad guards, refuses to save non-finite weights. `--amp-dtype fp16` adds a GradScaler.
2. **Dynamic Adaptive.** `--dynamic-adaptive`: the anchor for request i is chosen inside the training loop
   from the current drifted weights (`anchor_assignment.dynamic_select_anchor`): semantic similarity,
   relative k/v move cost under current weights, alignment with the realized earlier updates, load penalty.
   Choice and all candidate scores are logged in `training_log.json` (`selection`).
   The old precomputed list is kept only as optional ablation `AdaptiveStatic` (`--strategies ... AdaptiveStatic`).
3. **Independent fixed.** Each target gets its own anchor (max ceil(N/pool) uses, Hungarian matching);
   the old argmax reused Horses 5 times.
4. **Resume.** Relaunch continues from the last finite step (`--resume` is always passed by the driver).
5. **Evaluation budget.** UA/RA-I/RA-C at steps 4, 8, 12 with 2 seeds by default (`--eval-endpoints`, `--seeds`);
   drift and update-cosine are computed for every step. Output root: `AdaptiveAnchor_v2`.
6. No GPU guard (set `GUARD=1` to restore). Run `smoke_test.sh` first.

Not executed end-to-end: no GPU here; only py_compile / bash -n were run.

## Early-stopping variant (this folder)
`--early-stop`: every `--ua-check-interval` updates the trainer samples ONLY the current target
(x the 12 retained styles for objects / 12 objects for styles, `--ua-seeds` seeds, `--ua-infer-steps` steps),
classifies with the repo classifier and stops the concept at UA >= `--ua-threshold` (99, as the repo's ConAbl
trainer) or at `--steps-per-concept` (the cap). The UA the concept ended at, the updates used and the
UA history go into `training_log.json`. If the check crashes it prints a warning and trains to the cap.
With 1 seed x 12 images UA moves in steps of 8.3%, so "99" means all 12 images lost the concept.
Not run end-to-end here (no GPU in the sandbox).
