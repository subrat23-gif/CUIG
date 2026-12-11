# Task 2: Adaptive Anchor Assignment for Continual Unlearning (code)

Sequential ConAbl-style unlearning of 12 concepts (objects or styles) with three anchor-assignment
strategies: Shared, Independent, Adaptive (dynamic). Evaluation uses the CUIG repository's own
Evaluation/UnlearnCanvas/sample.py and evaluate.py, base model and classifier.

Put this folder inside the CUIG repository (e.g. /home/dse_413/CUIG/task_2_code).

## Files
- train_adaptive_conabl.py  - our reimplementation of the ConAbl training loop (only attn2.to_k / to_v are trained,
                              fp32 weights under bf16 autocast), sequential, with resume, UA-based early stop,
                              per-step drift and update-vector logging, and the dynamic Adaptive anchor choice.
- anchor_assignment.py      - candidate pools, Shared / Independent assignments, adaptive scoring (dynamic_select_anchor).
- run_anchor_strategies_eval.py - driver: assignments -> training -> sampling/evaluation -> drift, update cosine, comparison json.
- run_task2_adaptive_anchor.sh  - launcher (env vars: DOMAIN, REPO_ROOT, TASK_DIR, OUTPUT_ROOT, EXTRA_ARGS).
- smoke_test.sh             - 8-iteration check of the dynamic path (saves nothing).
- dry_run_dynamic.py        - CPU-only test of the Adaptive selector over 12 simulated requests.
- make_report.py            - builds a comparison table from the run folders.

## Settings of the reported runs
steps-per-concept 3200 (cap), --early-stop, --ua-check-interval 400, --ua-seeds 188 288 588 688 888,
--eval-endpoints 12, --seeds 188 288 588 688 888, learning rate 2e-6, batch size 1, 24 anchor images.

    REPO_ROOT=/home/dse_413/CUIG TASK_DIR=/home/dse_413/CUIG/task_2_code \
    OUTPUT_ROOT=/home/dse_413/cuig_outputs/AdaptiveAnchor_object \
    EXTRA_ARGS="--steps-per-concept 3200 --early-stop --ua-check-interval 400 --ua-seeds 188 288 588 688 888 --eval-endpoints 12 --seeds 188 288 588 688 888" \
    DOMAIN=object bash run_task2_adaptive_anchor.sh

Use DOMAIN=style for styles. Add "--strategies Shared" (or Independent / Adaptive) to EXTRA_ARGS to run one strategy.

## Notes
- The object run's first four Shared concepts were trained before the cap existed (no cap).
- --ua-patience (off by default) was not used for the reported runs.
- This folder is a consolidated rebuild of the code that ran (object runs used task_2_es, style runs task_2_style,
  which differ only by the style target-prompt fix; object prompts are identical in both). If you submit code,
  prefer the exact folders on the server.
- Differences from the original ConAbl: fixed prompt pair per concept, no caption lists / augmentation / mask,
  batch 1, lr 2e-6, 24 anchor images, anchor-preservation loss always on.
