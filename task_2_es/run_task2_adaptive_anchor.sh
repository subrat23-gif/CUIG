#!/usr/bin/env bash
# Task 2: Adaptive Anchor Assignment for Continual Unlearning.
# Mirrors task_1/run_taam_full_object.sh conventions.
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/dse_413/CUIG}"
TASK_DIR="${TASK_DIR:-$REPO_ROOT/task_2}"
PYTHON="${PYTHON:-/home/dse_413/.conda/envs/cuig_paper/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dse_413/cuig_outputs/AdaptiveAnchor_v2}"
DOMAIN="${DOMAIN:-object}"          # object | style
STEPS_PER_CONCEPT="${STEPS_PER_CONCEPT:-400}"
NUM_ANCHOR_IMAGES="${NUM_ANCHOR_IMAGES:-24}"
DEVICE="${DEVICE:-cuda:0}"

[[ -x "$PYTHON" ]] || { echo "Python not executable: $PYTHON" >&2; exit 1; }
[[ -f "$TASK_DIR/run_anchor_strategies_eval.py" ]] || { echo "Missing orchestrator script in $TASK_DIR" >&2; exit 1; }

# GPU guard removed on purpose: Task 2 is allowed to share the GPU with Task 1
# (set GUARD=1 to re-enable the old refuse-if-busy behaviour).
if [[ "${GUARD:-0}" == "1" ]] && pgrep -af '[t]rain_conabl.py|[t]rain_adaptive_conabl.py|[s]ample.py|[e]valuate.py|[t]hreshold_sweep.py' >/tmp/task2_active_gpu_jobs.txt; then
  echo "Another CUIG process active:" >&2; cat /tmp/task2_active_gpu_jobs.txt >&2; exit 1
fi

mkdir -p "$OUTPUT_ROOT/logs"
LOG="$OUTPUT_ROOT/logs/task2_${DOMAIN}.log"

echo "Starting Task 2 (domain=$DOMAIN) -- log: $LOG"
"$PYTHON" -u "$TASK_DIR/run_anchor_strategies_eval.py" \
  --repo-root "$REPO_ROOT" \
  --python "$PYTHON" \
  --domain "$DOMAIN" \
  --output-root "$OUTPUT_ROOT" \
  --steps-per-concept "$STEPS_PER_CONCEPT" \
  --num-anchor-images "$NUM_ANCHOR_IMAGES" \
  --device "$DEVICE" ${EXTRA_ARGS:-} 2>&1 | tee "$LOG"

echo "TASK 2 ($DOMAIN) COMPLETE. Comparison file:"
echo "  $OUTPUT_ROOT/$(python3 - <<PY
d="$DOMAIN"
print(d.capitalize())
PY
)/anchor_strategy_comparison.json"

# Run detached, e.g.:
#   nohup bash run_task2_adaptive_anchor.sh > /tmp/task2.master.log 2>&1 < /dev/null &
#   echo $! > /tmp/task2.pid
