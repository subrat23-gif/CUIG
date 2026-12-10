#!/usr/bin/env bash
# Two-concept TIES-aware calibration + cumulative merge/evaluation pilot.
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/dse_413/CUIG}"
PYTHON="${PYTHON:-/home/dse_413/.conda/envs/cuig_paper/bin/python}"
TASK_DIR="${TASK_DIR:-$REPO_ROOT/task_1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dse_413/cuig_outputs/ThresholdAwareMerging}"
SWEEP_ROOT="$OUTPUT_ROOT/TIESAwareThresholdSweeps"
PILOT_ROOT="$OUTPUT_ROOT/TIESAwarePilot/Object"
LOG_ROOT="$OUTPUT_ROOT/logs/TIESAwarePilot"

[[ -x "$PYTHON" ]] || { echo "Python not found: $PYTHON" >&2; exit 1; }
[[ -f "$TASK_DIR/ties_aware_threshold_sweep.py" ]] || { echo "Missing $TASK_DIR/ties_aware_threshold_sweep.py" >&2; exit 1; }
[[ -f "$TASK_DIR/ties_aware_pilot_merge_eval.py" ]] || { echo "Missing $TASK_DIR/ties_aware_pilot_merge_eval.py" >&2; exit 1; }
mkdir -p "$SWEEP_ROOT/Object" "$PILOT_ROOT" "$LOG_ROOT"

# Pilot exactly matches the released thruBirds TIES endpoint: lambda=1.25, top-k=0.20.
for concept in Bears Birds; do
  echo "========== TIES-AWARE CALIBRATION: Object/$concept, top_k=0.20 =========="
  "$PYTHON" -u "$TASK_DIR/ties_aware_threshold_sweep.py" \
    --repo-root "$REPO_ROOT" \
    --domain object \
    --concept "$concept" \
    --top-k 0.20 \
    --alpha-min 0.0 \
    --alpha-max 3.0 \
    --coarse-step 0.25 \
    --refine-step 0.05 \
    --target-ua 99.0 \
    --seed 188 288 588 688 888 \
    --device cuda:0
  echo "========== FINISHED CALIBRATION: $concept =========="
done

echo "========== BUILD + EVALUATE BEARS+BIRDS PILOT =========="
"$PYTHON" -u "$TASK_DIR/ties_aware_pilot_merge_eval.py" \
  --repo-root "$REPO_ROOT" \
  --python "$PYTHON" \
  --threshold-file "$SWEEP_ROOT/Object/thresholds.json" \
  --output-root "$PILOT_ROOT" \
  --device cuda:0

echo "TIES-AWARE TWO-CONCEPT PILOT COMPLETED"
