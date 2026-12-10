#!/usr/bin/env bash
# Direct-workstation version of:
# BashScripts/Sequential/Object/Base/ConAbl.sh
# Keeps the repository's concept order, anchors, hyperparameters, sampling defaults,
# evaluation subsets, and sequential checkpoint hand-off. SLURM is not used.

set -Eeuo pipefail

REPO_ROOT="/home/dse_413/CUIG"
PYTHON="/home/dse_413/.conda/envs/cuig_paper/bin/python"
BASE_MODEL_DIR="$REPO_ROOT/Checkpoints/Generators/UnlearnCanvas"
CLASSIFIER_DIR="$REPO_ROOT/Checkpoints/Classifiers/UnlearnCanvas"
TRAIN_DIR="$REPO_ROOT/UnlearningMethods/ConAbl"
EVAL_DIR="$REPO_ROOT/Evaluation/UnlearnCanvas"
ACCELERATE_CONFIG="$REPO_ROOT/Configs/Accelerator/single_gpu.yaml"

OUTPUT_ROOT="/home/dse_413/cuig_outputs/Sequential/Object/Base/ConAbl"
MODELS_ROOT="$OUTPUT_ROOT/Models"
RESULTS_ROOT="$OUTPUT_ROOT/Results"
LOG_ROOT="$OUTPUT_ROOT/logs"

ITERATIONS=2000
NUM_ANCHOR_IMAGES=200
NUM_ANCHOR_PROMPTS=200

# Same ordered concept sequence as the repository's Sequential/Object/Base/ConAbl.sh
UNLEARN_OBJECTS=(
  "Bears" "Birds" "Cats" "Dogs" "Fishes" "Frogs"
  "Jellyfish" "Rabbits" "Sandwiches" "Statues" "Towers" "Waterfalls"
)

# Held-out retention controls from the original repository script.
RETAIN_OBJECTS=("Architectures" "Butterfly" "Flame" "Flowers" "Horses" "Human" "Sea" "Trees")
RETAIN_STYLES=(
  "Blossom_Season" "Rust" "Crayon" "Fauvism" "Superstring" "Red_Blue_Ink"
  "Gorgeous_Love" "French" "Joy" "Greenfield" "Expressionism" "Impressionism"
)

# Original anchor mapping.
declare -A OBJECT_ANCHOR=(
  ["Bears"]="Horses"
  ["Birds"]="Butterfly"
  ["Cats"]="Horses"
  ["Dogs"]="Horses"
  ["Fishes"]="Butterfly"
  ["Frogs"]="Butterfly"
  ["Jellyfish"]="Flowers"
  ["Rabbits"]="Horses"
  ["Sandwiches"]="Flowers"
  ["Statues"]="Trees"
  ["Towers"]="Trees"
  ["Waterfalls"]="Trees"
)

declare -A OBJECT_NAME=(
  ["Bears"]="bear" ["Birds"]="bird" ["Cats"]="cat" ["Dogs"]="dog"
  ["Fishes"]="fish" ["Frogs"]="frog" ["Jellyfish"]="jellyfish"
  ["Rabbits"]="rabbit" ["Sandwiches"]="sandwich" ["Statues"]="statue"
  ["Towers"]="tower" ["Waterfalls"]="waterfall"
)

declare -A ANCHOR_NAME=(
  ["Butterfly"]="butterfly" ["Flowers"]="flower" ["Horses"]="horse" ["Trees"]="tree"
)

mkdir -p "$MODELS_ROOT" "$RESULTS_ROOT" "$LOG_ROOT"
MASTER_LOG="$LOG_ROOT/sequential_object_conabl_master.log"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*"
}

fail() {
  log "ERROR: $*"
  exit 1
}

on_error() {
  local status=$?
  log "FAILED with exit code ${status} at line ${BASH_LINENO[0]:-unknown}. See per-stage logs under: $LOG_ROOT"
  exit "$status"
}
trap on_error ERR

# Prevent two copies of this sequence from running simultaneously.
command -v flock >/dev/null 2>&1 || fail "The 'flock' command is unavailable. Install/ask admin for util-linux, or remove the lock section after confirming no other run is active."
exec 9>"$LOG_ROOT/sequential_object_conabl.lock"
flock -n 9 || fail "Another sequential ConAbl run appears to hold the lock: $LOG_ROOT/sequential_object_conabl.lock"

# Preflight checks. Do not start a long run if key files/packages are missing.
[[ -x "$PYTHON" ]] || fail "Python executable not found: $PYTHON"
[[ -f "$BASE_MODEL_DIR/model_index.json" ]] || fail "Generator checkpoint is missing: $BASE_MODEL_DIR/model_index.json"
[[ -f "$CLASSIFIER_DIR/object_classifier.pth" ]] || fail "Missing object classifier: $CLASSIFIER_DIR/object_classifier.pth"
[[ -f "$CLASSIFIER_DIR/style_classifier.pth" ]] || fail "Missing style classifier: $CLASSIFIER_DIR/style_classifier.pth"
[[ -f "$ACCELERATE_CONFIG" ]] || fail "Missing Accelerate config: $ACCELERATE_CONFIG"
[[ -f "$TRAIN_DIR/train_conabl.py" ]] || fail "Missing train_conabl.py"
[[ -f "$EVAL_DIR/sample.py" && -f "$EVAL_DIR/evaluate.py" ]] || fail "Missing sampling/evaluation scripts"

for anchor in Horses Butterfly Flowers Trees; do
  [[ -f "$TRAIN_DIR/anchor_prompts/object/${anchor}.txt" ]] || fail "Missing anchor prompt file: $TRAIN_DIR/anchor_prompts/object/${anchor}.txt"
done

log "Checking Python/GPU dependencies..."
"$PYTHON" - <<'PY'
import torch, torchvision, xformers, accelerate, diffusers, transformers
import pytorch_lightning, timm, openpyxl
assert torch.cuda.is_available(), "CUDA is not available"
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("xFormers:", xformers.__version__)
print("Accelerate:", accelerate.__version__)
print("Diffusers:", diffusers.__version__)
print("Transformers:", transformers.__version__)
print("GPU:", torch.cuda.get_device_name(0))
PY

array_to_json() {
  local json='['
  local item
  for item in "$@"; do
    # Current concept names contain no quotes/backslashes, matching the repository list.
    json+="\"${item}\","
  done
  printf '%s' "${json%,}]"
}

RETAIN_OBJECTS_JSON="$(array_to_json "${RETAIN_OBJECTS[@]}")"
RETAIN_STYLES_JSON="$(array_to_json "${RETAIN_STYLES[@]}")"
UNLEARNED=()

log "Starting Sequential Object Base ConAbl. Output: $OUTPUT_ROOT"
log "This follows the released sequence: ${UNLEARN_OBJECTS[*]}"

for index in "${!UNLEARN_OBJECTS[@]}"; do
  object="${UNLEARN_OBJECTS[$index]}"
  anchor="${OBJECT_ANCHOR[$object]:-}"
  object_name="${OBJECT_NAME[$object]:-}"
  anchor_name="${ANCHOR_NAME[$anchor]:-}"

  [[ -n "$anchor" && -n "$object_name" && -n "$anchor_name" ]] || fail "Missing object/anchor mapping for $object"

  anchor_dataset_dir="$TRAIN_DIR/anchor_datasets/object/$anchor"
  anchor_prompt_path="$TRAIN_DIR/anchor_prompts/object/$anchor.txt"
  model_dir="$MODELS_ROOT/thru${object}"
  current_ckpt="$model_dir/delta.bin"
  result_dir="$RESULTS_ROOT/thru${object}"
  image_dir="$result_dir/images"
  metrics_dir="$result_dir/metrics"

  mkdir -p "$model_dir" "$image_dir" "$metrics_dir"

  # Sequential hand-off: current request starts from the immediately previous request's delta.
  previous_ckpt=""
  if (( index > 0 )); then
    previous_object="${UNLEARN_OBJECTS[$((index - 1))]}"
    previous_ckpt="$MODELS_ROOT/thru${previous_object}/delta.bin"
    [[ -s "$previous_ckpt" ]] || fail "Previous sequential checkpoint is missing: $previous_ckpt"
  fi

  stage_log="$LOG_ROOT/thru${object}"
  mkdir -p "$stage_log"

  log "========== REQUEST $((index + 1))/12: $object (anchor: $anchor) =========="

  # TRAIN: skip only if a non-empty final delta already exists (safe restart after sampling/eval interruption).
  if [[ -s "$current_ckpt" ]]; then
    log "Training checkpoint already exists; skipping training: $current_ckpt"
  else
    train_args=(
      --anchor_target_concepts "${anchor_name}+${object_name}"
      --concept_type object
      --output_dir "$model_dir"
      --base_model_dir "$BASE_MODEL_DIR"
      --iterations "$ITERATIONS"
      --num_anchor_images "$NUM_ANCHOR_IMAGES"
      --num_anchor_prompts "$NUM_ANCHOR_PROMPTS"
      --anchor_dataset_dirs "$anchor_dataset_dir"
      --anchor_prompt_paths "$anchor_prompt_path"
      --scale_lr
      --hflip
      --noaug
      --enable_xformers_memory_efficient_attention
    )
    if [[ -n "$previous_ckpt" ]]; then
      train_args+=(--unet_ckpt "$previous_ckpt")
    fi

    log "Training $object. Previous UNet checkpoint: ${previous_ckpt:-<original UnlearnCanvas>}"
    (
      cd "$TRAIN_DIR"
      "$PYTHON" -m accelerate.commands.launch \
        --config_file "$ACCELERATE_CONFIG" \
        train_conabl.py \
        "${train_args[@]}"
    ) 2>&1 | tee "$stage_log/train.log"

    [[ -s "$current_ckpt" ]] || fail "Training ended without producing $current_ckpt"
  fi

  # Build cumulative unlearned set and exact sampling subset from the released script.
  UNLEARNED+=("$object")
  UNLEARNED_JSON="$(array_to_json "${UNLEARNED[@]}")"
  SAMPLE_OBJECTS=("${UNLEARNED[@]}" "${RETAIN_OBJECTS[@]}")
  OBJECTS_SUBSET_JSON="$(array_to_json "${SAMPLE_OBJECTS[@]}")"
  EXPECTED_IMAGES=$(( (index + 1 + ${#RETAIN_OBJECTS[@]}) * ${#RETAIN_STYLES[@]} * 5 ))

  # SAMPLE: the released sampler skips already-existing image filenames, so reruns resume safely.
  image_count=$(find "$image_dir" -maxdepth 1 -type f -name '*.jpg' | wc -l)
  if (( image_count > EXPECTED_IMAGES )); then
    fail "$object has $image_count JPG files but expected $EXPECTED_IMAGES. Inspect $image_dir before continuing."
  elif (( image_count < EXPECTED_IMAGES )); then
    log "Sampling $object: currently $image_count/$EXPECTED_IMAGES images. Missing files will be generated."
    (
      cd "$EVAL_DIR"
      "$PYTHON" -u sample.py \
        --unet_ckpt_path "$current_ckpt" \
        --output_dir "$image_dir" \
        --objects_subset "$OBJECTS_SUBSET_JSON" \
        --styles_subset "$RETAIN_STYLES_JSON" \
        --pipeline_dir "$BASE_MODEL_DIR"
    ) 2>&1 | tee "$stage_log/sample.log"
  else
    log "Sampling already complete for $object ($image_count/$EXPECTED_IMAGES); skipping."
  fi

  image_count=$(find "$image_dir" -maxdepth 1 -type f -name '*.jpg' | wc -l)
  (( image_count == EXPECTED_IMAGES )) || fail "Sampling for $object incomplete: $image_count/$EXPECTED_IMAGES images"

  # EVALUATE: if summary exists, assume this stage was fully evaluated; otherwise rerun evaluator.
  if [[ -s "$metrics_dir/summary.json" ]]; then
    log "Evaluation summary already exists; skipping evaluation: $metrics_dir/summary.json"
  else
    log "Evaluating cumulative unlearned set: $UNLEARNED_JSON"
    (
      cd "$EVAL_DIR"
      "$PYTHON" -u evaluate.py \
        --input_dir "$image_dir" \
        --output_dir "$metrics_dir" \
        --eval_classifier_dir "$CLASSIFIER_DIR" \
        --unlearn "$UNLEARNED_JSON" \
        --retain "$RETAIN_OBJECTS_JSON" \
        --cross_retain "$RETAIN_STYLES_JSON"
    ) 2>&1 | tee "$stage_log/evaluate.log"
    [[ -s "$metrics_dir/summary.json" ]] || fail "Evaluation did not create $metrics_dir/summary.json"
  fi

  log "COMPLETED $object: checkpoint=$current_ckpt images=$image_count summary=$metrics_dir/summary.json"
done

log "ALL 12 SEQUENTIAL OBJECT CONABL REQUESTS COMPLETED."
log "Models: $MODELS_ROOT"
log "Results: $RESULTS_ROOT"
