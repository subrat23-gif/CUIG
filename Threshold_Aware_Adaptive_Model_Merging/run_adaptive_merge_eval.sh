#!/usr/bin/env bash
# Compare released TIES baseline vs threshold-adaptive TIES on cumulative prefixes.
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/dse_413/CUIG}"
PYTHON="${PYTHON:-/home/dse_413/.conda/envs/cuig_paper/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dse_413/cuig_outputs/ThresholdAwareMerging}"
INDEPENDENT_ROOT="${INDEPENDENT_ROOT:-/home/dse_413/cuig_outputs/Independent}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-$REPO_ROOT/Checkpoints/Generators/UnlearnCanvas}"
CLASSIFIER_DIR="${CLASSIFIER_DIR:-$REPO_ROOT/Checkpoints/Classifiers/UnlearnCanvas}"
EVAL_DIR="$REPO_ROOT/Evaluation/UnlearnCanvas"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() { echo "Usage: bash run_adaptive_merge_eval.sh object|style"; }
[[ $# -eq 1 ]] || { usage >&2; exit 2; }
DOMAIN="$1"
[[ "$DOMAIN" == object || "$DOMAIN" == style ]] || { usage >&2; exit 2; }
DOMAIN_CAP="$( [[ "$DOMAIN" == object ]] && echo Object || echo Style )"

if [[ "$DOMAIN" == object ]]; then
  CONCEPTS=(Bears Birds Cats Dogs Fishes Frogs Jellyfish Rabbits Sandwiches Statues Towers Waterfalls)
  RETAIN=(Architectures Butterfly Flame Flowers Horses Human Sea Trees)
  CROSS=(Blossom_Season Rust Crayon Fauvism Superstring Red_Blue_Ink Gorgeous_Love French Joy Greenfield Expressionism Impressionism)
  THRESHOLD_FILE="$OUTPUT_ROOT/ThresholdSweeps/Object/thresholds.json"
else
  CONCEPTS=(Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh Neon_Lines Picasso On_Fire Magic_Cube Winter Vibrant_Flow)
  RETAIN=(Blossom_Season Rust Crayon Fauvism Superstring Red_Blue_Ink Gorgeous_Love French Joy Greenfield Expressionism Impressionism)
  CROSS=(Architectures Butterfly Flame Flowers Horses Human Sea Trees)
  THRESHOLD_FILE="$OUTPUT_ROOT/ThresholdSweeps/Style/thresholds.json"
fi

[[ -x "$PYTHON" ]] || { echo "Python not executable: $PYTHON" >&2; exit 1; }
[[ -f "$THRESHOLD_FILE" ]] || { echo "Missing threshold file: $THRESHOLD_FILE" >&2; exit 1; }
[[ -f "$EVAL_DIR/evaluate.py" && -f "$EVAL_DIR/sample.py" ]] || { echo "Missing UnlearnCanvas evaluation scripts" >&2; exit 1; }

json_array() { local out='[' x; for x in "$@"; do out+="\"$x\","; done; printf '%s]' "${out%,}"; }
runlog() { local log="$1"; shift; mkdir -p "$(dirname "$log")"; echo "RUN: $*" | tee -a "$log"; "$@" 2>&1 | tee -a "$log"; }
count_jpg() { find "$1" -maxdepth 1 -type f -name '*.jpg' | wc -l | tr -d ' '; }

# Builds the original TIES checkpoints and the adaptive TIES checkpoints.
runlog "$OUTPUT_ROOT/logs/${DOMAIN}_merge.log" "$PYTHON" -u "$SCRIPT_DIR/adaptive_ties_merge.py" \
  --repo-root "$REPO_ROOT" --base-model-dir "$BASE_MODEL_DIR" \
  --threshold-file "$THRESHOLD_FILE" --domain "$DOMAIN" --output-root "$OUTPUT_ROOT" \
  --independent-root "$INDEPENDENT_ROOT" --device cpu

CUMULATIVE=()
for concept in "${CONCEPTS[@]}"; do
  CUMULATIVE+=("$concept")
  # The released TIES launcher has no coefficient configuration for the first
  # one-concept prefix, so comparison starts at prefix 2, matching that launcher.
  (( ${#CUMULATIVE[@]} >= 2 )) || continue
  endpoint="$concept"
  unlearn_json="$(json_array "${CUMULATIVE[@]}")"
  retain_json="$(json_array "${RETAIN[@]}")"
  cross_json="$(json_array "${CROSS[@]}")"
  if [[ "$DOMAIN" == object ]]; then
    sample_styles="$cross_json"
    sample_objects="$(json_array "${CUMULATIVE[@]}" "${RETAIN[@]}")"
    expected=$(( 5 * 12 * (${#CUMULATIVE[@]} + ${#RETAIN[@]}) ))
  else
    sample_styles="$(json_array "${CUMULATIVE[@]}" "${RETAIN[@]}")"
    sample_objects="$cross_json"
    expected=$(( 5 * 8 * (${#CUMULATIVE[@]} + ${#RETAIN[@]}) ))
  fi

  for variant in OriginalTIES ThresholdAdaptiveTIES; do
    MERGED="$OUTPUT_ROOT/$DOMAIN_CAP/$variant/thru$endpoint/merged_unet.pth"
    RESULT="$OUTPUT_ROOT/$DOMAIN_CAP/$variant/thru$endpoint"
    IMAGES="$RESULT/images"
    METRICS="$RESULT/metrics"
    LOG="$OUTPUT_ROOT/logs/${DOMAIN}_${variant}_thru${endpoint}.log"
    [[ -s "$MERGED" ]] || { echo "Missing merged checkpoint: $MERGED" >&2; exit 1; }
    mkdir -p "$IMAGES" "$METRICS"
    n="$(count_jpg "$IMAGES")"
    if (( n < expected )); then
      runlog "$LOG" "$PYTHON" -u "$EVAL_DIR/sample.py" \
        --unet_ckpt_path "$MERGED" --output_dir "$IMAGES" \
        --objects_subset "$sample_objects" --styles_subset "$sample_styles" \
        --pipeline_dir "$BASE_MODEL_DIR"
    fi
    n="$(count_jpg "$IMAGES")"
    (( n == expected )) || { echo "$variant thru$endpoint has $n/$expected images" >&2; exit 1; }
    if [[ ! -s "$METRICS/summary.json" ]]; then
      runlog "$LOG" "$PYTHON" -u "$EVAL_DIR/evaluate.py" \
        --input_dir "$IMAGES" --output_dir "$METRICS" \
        --eval_classifier_dir "$CLASSIFIER_DIR" \
        --unlearn "$unlearn_json" --retain "$retain_json" --cross_retain "$cross_json"
    else
      echo "Metrics already exist; skipping evaluation: $METRICS/summary.json"
    fi
    [[ -s "$METRICS/summary.json" ]] || { echo "Missing metrics: $METRICS/summary.json" >&2; exit 1; }
  done
done

echo "COMPLETED threshold-aware comparison for $DOMAIN"
