#!/usr/bin/env bash
# Run per-concept interpolation threshold sweeps using independent ConAbl deltas.
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/dse_413/CUIG}"
PYTHON="${PYTHON:-/home/dse_413/.conda/envs/cuig_paper/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dse_413/cuig_outputs/ThresholdAwareMerging}"
INDEPENDENT_ROOT="${INDEPENDENT_ROOT:-/home/dse_413/cuig_outputs/Independent}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-$REPO_ROOT/Checkpoints/Generators/UnlearnCanvas}"
CLASSIFIER_DIR="${CLASSIFIER_DIR:-$REPO_ROOT/Checkpoints/Classifiers/UnlearnCanvas}"

usage() { echo "Usage: bash run_threshold_sweeps.sh object|style"; }
[[ $# -eq 1 ]] || { usage >&2; exit 2; }
DOMAIN="$1"
[[ "$DOMAIN" == object || "$DOMAIN" == style ]] || { usage >&2; exit 2; }

if [[ "$DOMAIN" == object ]]; then
  CONCEPTS=(Bears Birds Cats Dogs Fishes Frogs Jellyfish Rabbits Sandwiches Statues Towers Waterfalls)
else
  CONCEPTS=(Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh Neon_Lines Picasso On_Fire Magic_Cube Winter Vibrant_Flow)
fi

[[ -x "$PYTHON" ]] || { echo "Python not executable: $PYTHON" >&2; exit 1; }
[[ -f "$BASE_MODEL_DIR/model_index.json" ]] || { echo "Missing generator: $BASE_MODEL_DIR" >&2; exit 1; }
for f in object_classifier.pth style_classifier.pth; do
  [[ -f "$CLASSIFIER_DIR/$f" ]] || { echo "Missing classifier: $CLASSIFIER_DIR/$f" >&2; exit 1; }
done

DOMAIN_CKPT_ROOT="$INDEPENDENT_ROOT/$([[ "$DOMAIN" == object ]] && echo Object || echo Style)/Base/ConAbl/Models"
MISSING=()
for c in "${CONCEPTS[@]}"; do [[ -s "$DOMAIN_CKPT_ROOT/$c/delta.bin" ]] || MISSING+=("$DOMAIN_CKPT_ROOT/$c/delta.bin"); done
if (( ${#MISSING[@]} )); then
  echo "Missing independent checkpoints. Run the independent base ConAbl stage first:" >&2
  printf '  %s\n' "${MISSING[@]}" >&2
  echo "Do not substitute sequential or simultaneous checkpoints." >&2
  exit 1
fi

for concept in "${CONCEPTS[@]}"; do
  echo "========== THRESHOLD SWEEP: $DOMAIN / $concept =========="
  "$PYTHON" -u "$(dirname "$0")/threshold_sweep.py" \
    --repo-root "$REPO_ROOT" \
    --base-model-dir "$BASE_MODEL_DIR" \
    --classifier-dir "$CLASSIFIER_DIR" \
    --output-root "$OUTPUT_ROOT" \
    --independent-root "$INDEPENDENT_ROOT" \
    --domain "$DOMAIN" \
    --concept "$concept" \
    --alpha-min 0.0 --alpha-max 3.0 \
    --coarse-step 0.25 --refine-step 0.05 \
    --target-ua 99.0 \
    --seed 188 288 588 688 888 \
    --device cuda:0
  echo "========== COMPLETED: $DOMAIN / $concept =========="
done

echo "ALL THRESHOLD SWEEPS COMPLETED: $DOMAIN"
