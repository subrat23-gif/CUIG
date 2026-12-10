#!/usr/bin/env bash
# Direct-workstation runner for CUIG base ConAbl experiments.
# Mirrors the repository launchers while replacing SLURM with local Accelerate.
# Usage: bash run_cuig_base_experiment.sh <sim-object|seq-style|sim-style|ind-object|ind-style>

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/dse_413/CUIG}"
PYTHON="${PYTHON:-/home/dse_413/.conda/envs/cuig_paper/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dse_413/cuig_outputs}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-$REPO_ROOT/Checkpoints/Generators/UnlearnCanvas}"
CLASSIFIER_DIR="${CLASSIFIER_DIR:-$REPO_ROOT/Checkpoints/Classifiers/UnlearnCanvas}"
TRAIN_DIR="$REPO_ROOT/UnlearningMethods/ConAbl"
EVAL_DIR="$REPO_ROOT/Evaluation/UnlearnCanvas"
ACCELERATE_CONFIG="$REPO_ROOT/Configs/Accelerator/single_gpu.yaml"

UNLEARN_OBJECTS=(Bears Birds Cats Dogs Fishes Frogs Jellyfish Rabbits Sandwiches Statues Towers Waterfalls)
RETAIN_OBJECTS=(Architectures Butterfly Flame Flowers Horses Human Sea Trees)
UNLEARN_STYLES=(Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh Neon_Lines Picasso On_Fire Magic_Cube Winter Vibrant_Flow)
RETAIN_STYLES=(Blossom_Season Rust Crayon Fauvism Superstring Red_Blue_Ink Gorgeous_Love French Joy Greenfield Expressionism Impressionism)

usage() {
  cat <<'USAGE'
Usage:
  bash run_cuig_base_experiment.sh sim-object
  bash run_cuig_base_experiment.sh seq-style
  bash run_cuig_base_experiment.sh sim-style
  bash run_cuig_base_experiment.sh ind-object
  bash run_cuig_base_experiment.sh ind-style

Stages are deliberately run one at a time. Launch with nohup if it must survive SSH disconnect:
  nohup bash run_cuig_base_experiment.sh sim-object > /path/to/sim-object.master.log 2>&1 < /dev/null &
USAGE
}

[[ $# -eq 1 ]] || { usage; exit 2; }
STAGE="$1"
case "$STAGE" in sim-object|seq-style|sim-style|ind-object|ind-style) ;; *) usage; exit 2 ;; esac

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
fail() { log "ERROR: $*"; exit 1; }
on_error() { local rc=$?; log "FAILED rc=$rc near line ${BASH_LINENO[0]:-unknown}"; exit "$rc"; }
trap on_error ERR

[[ -x "$PYTHON" ]] || fail "Python not executable: $PYTHON"
[[ -f "$BASE_MODEL_DIR/model_index.json" ]] || fail "Missing generator: $BASE_MODEL_DIR/model_index.json"
[[ -f "$CLASSIFIER_DIR/object_classifier.pth" ]] || fail "Missing object classifier: $CLASSIFIER_DIR/object_classifier.pth"
[[ -f "$CLASSIFIER_DIR/style_classifier.pth" ]] || fail "Missing style classifier: $CLASSIFIER_DIR/style_classifier.pth"
[[ -f "$ACCELERATE_CONFIG" ]] || fail "Missing Accelerate config: $ACCELERATE_CONFIG"
[[ -f "$TRAIN_DIR/train_conabl.py" && -f "$EVAL_DIR/sample.py" && -f "$EVAL_DIR/evaluate.py" ]] || fail "Missing training/sampling/evaluation scripts"

log "Preflight: checking CUDA and runtime packages"
"$PYTHON" - <<'PY'
import torch, torchvision, xformers, accelerate, diffusers, transformers
import pytorch_lightning, timm, openpyxl
assert torch.cuda.is_available(), 'CUDA is not available'
print('torch', torch.__version__)
print('torchvision', torchvision.__version__)
print('xformers', xformers.__version__)
print('accelerate', accelerate.__version__)
print('diffusers', diffusers.__version__)
print('transformers', transformers.__version__)
print('GPU', torch.cuda.get_device_name(0))
PY

json_array() {
  local out='[' item
  for item in "$@"; do out+="\"${item}\","; done
  printf '%s]' "${out%,}"
}

runlog() {
  local logfile="$1"; shift
  mkdir -p "$(dirname "$logfile")"
  log "RUN: $*"
  "$@" 2>&1 | tee -a "$logfile"
}

count_jpg() { find "$1" -maxdepth 1 -type f -name '*.jpg' | wc -l | tr -d ' '; }

sample_if_needed() {
  local ckpt="$1" image_dir="$2" styles_json="$3" objects_json="$4" expected="$5" logfile="$6"
  mkdir -p "$image_dir"
  local count; count="$(count_jpg "$image_dir")"
  (( count <= expected )) || fail "Found $count JPGs in $image_dir but expected at most $expected"
  if (( count < expected )); then
    log "Sampling $image_dir: $count/$expected existing images; sampler will skip existing filenames."
    runlog "$logfile" "$PYTHON" -u "$EVAL_DIR/sample.py" \
      --unet_ckpt_path "$ckpt" --output_dir "$image_dir" \
      --objects_subset "$objects_json" --styles_subset "$styles_json" \
      --pipeline_dir "$BASE_MODEL_DIR"
  fi
  count="$(count_jpg "$image_dir")"
  (( count == expected )) || fail "Sampling incomplete for $image_dir: $count/$expected"
}

evaluate_if_needed() {
  local image_dir="$1" metrics_dir="$2" unlearn_json="$3" retain_json="$4" cross_json="$5" logfile="$6"
  mkdir -p "$metrics_dir"
  if [[ -s "$metrics_dir/summary.json" ]]; then
    log "Evaluation summary already exists; keeping $metrics_dir/summary.json"
  else
    runlog "$logfile" "$PYTHON" -u "$EVAL_DIR/evaluate.py" \
      --input_dir "$image_dir" --output_dir "$metrics_dir" \
      --eval_classifier_dir "$CLASSIFIER_DIR" \
      --unlearn "$unlearn_json" --retain "$retain_json" --cross_retain "$cross_json"
    [[ -s "$metrics_dir/summary.json" ]] || fail "Evaluator did not create $metrics_dir/summary.json"
  fi
}

# Shared maps for object experiments.
declare -A OBJECT_ANCHOR=(
  [Bears]=Horses [Birds]=Butterfly [Cats]=Horses [Dogs]=Horses
  [Fishes]=Butterfly [Frogs]=Butterfly [Jellyfish]=Flowers [Rabbits]=Horses
  [Sandwiches]=Flowers [Statues]=Trees [Towers]=Trees [Waterfalls]=Trees
)
declare -A OBJECT_WORD=(
  [Bears]=bear [Birds]=bird [Cats]=cat [Dogs]=dog [Fishes]=fish [Frogs]=frog
  [Jellyfish]=jellyfish [Rabbits]=rabbit [Sandwiches]=sandwich [Statues]=statue
  [Towers]=tower [Waterfalls]=waterfall
)
declare -A ANCHOR_WORD=([Horses]=horse [Butterfly]=butterfly [Flowers]=flower [Trees]=tree)

run_independent_object() {
  local root="$OUTPUT_ROOT/Independent/Object/Base/ConAbl"
  local models="$root/Models" results="$root/Results" logs="$root/logs"
  local retained_obj_json retained_style_json
  retained_obj_json="$(json_array "${RETAIN_OBJECTS[@]}")"
  retained_style_json="$(json_array "${RETAIN_STYLES[@]}")"
  for obj in "${UNLEARN_OBJECTS[@]}"; do
    local anchor="${OBJECT_ANCHOR[$obj]}" word="${OBJECT_WORD[$obj]}" aword="${ANCHOR_WORD[${OBJECT_ANCHOR[$obj]}]}"
    local mdir="$models/$obj" rdir="$results/$obj" idir="$results/$obj/images" met="$results/$obj/metrics"
    local unlearn_json objects_json expected
    unlearn_json="$(json_array "$obj")"; objects_json="$(json_array "$obj" "${RETAIN_OBJECTS[@]}")"
    expected=$(( (1 + ${#RETAIN_OBJECTS[@]}) * ${#RETAIN_STYLES[@]} * 5 ))
    mkdir -p "$mdir" "$rdir" "$logs/$obj"
    log "INDEPENDENT OBJECT: $obj (anchor $anchor)"
    if [[ ! -s "$mdir/delta.bin" ]]; then
      runlog "$logs/$obj/train.log" "$PYTHON" -m accelerate.commands.launch --config_file "$ACCELERATE_CONFIG" \
        "$TRAIN_DIR/train_conabl.py" \
        --anchor_target_concepts "${aword}+${word}" --concept_type object \
        --output_dir "$mdir" --base_model_dir "$BASE_MODEL_DIR" --iterations 2000 \
        --num_anchor_images 200 --num_anchor_prompts 200 \
        --anchor_dataset_dirs "$TRAIN_DIR/anchor_datasets/object/$anchor" \
        --anchor_prompt_paths "$TRAIN_DIR/anchor_prompts/object/$anchor.txt" \
        --scale_lr --hflip --noaug --enable_xformers_memory_efficient_attention
    else log "Checkpoint exists, skipping training: $mdir/delta.bin"; fi
    [[ -s "$mdir/delta.bin" ]] || fail "Missing independent checkpoint $mdir/delta.bin"
    sample_if_needed "$mdir/delta.bin" "$idir" "$retained_style_json" "$objects_json" "$expected" "$logs/$obj/sample.log"
    evaluate_if_needed "$idir" "$met" "$unlearn_json" "$retained_obj_json" "$retained_style_json" "$logs/$obj/evaluate.log"
  done
}

run_independent_style() {
  local root="$OUTPUT_ROOT/Independent/Style/Base/ConAbl"
  local models="$root/Models" results="$root/Results" logs="$root/logs"
  local retained_obj_json retained_style_json
  retained_obj_json="$(json_array "${RETAIN_OBJECTS[@]}")"
  retained_style_json="$(json_array "${RETAIN_STYLES[@]}")"
  local anchor_dir="$TRAIN_DIR/anchor_datasets/style/Laion" anchor_prompts="$TRAIN_DIR/anchor_prompts/style/Laion.txt"
  [[ -f "$anchor_prompts" ]] || fail "Missing style anchor prompts: $anchor_prompts"
  for style in "${UNLEARN_STYLES[@]}"; do
    local mdir="$models/$style" idir="$results/$style/images" met="$results/$style/metrics"
    local unlearn_json styles_json expected
    unlearn_json="$(json_array "$style")"; styles_json="$(json_array "$style" "${RETAIN_STYLES[@]}")"
    expected=$(( (1 + ${#RETAIN_STYLES[@]}) * ${#RETAIN_OBJECTS[@]} * 5 ))
    mkdir -p "$mdir" "$results/$style" "$logs/$style"
    log "INDEPENDENT STYLE: $style"
    if [[ ! -s "$mdir/delta.bin" ]]; then
      runlog "$logs/$style/train.log" "$PYTHON" -m accelerate.commands.launch --config_file "$ACCELERATE_CONFIG" \
        "$TRAIN_DIR/train_conabl.py" --anchor_target_concepts "$style" --concept_type style \
        --output_dir "$mdir" --base_model_dir "$BASE_MODEL_DIR" --iterations 1000 \
        --num_anchor_images 200 --num_anchor_prompts 200 \
        --anchor_dataset_dirs "$anchor_dir" --anchor_prompt_paths "$anchor_prompts" \
        --scale_lr --hflip --noaug --enable_xformers_memory_efficient_attention
    else log "Checkpoint exists, skipping training: $mdir/delta.bin"; fi
    [[ -s "$mdir/delta.bin" ]] || fail "Missing independent checkpoint $mdir/delta.bin"
    sample_if_needed "$mdir/delta.bin" "$idir" "$styles_json" "$retained_obj_json" "$expected" "$logs/$style/sample.log"
    evaluate_if_needed "$idir" "$met" "$unlearn_json" "$retained_style_json" "$retained_obj_json" "$logs/$style/evaluate.log"
  done
}

run_sequential_style() {
  local root="$OUTPUT_ROOT/Sequential/Style/Base/ConAbl"
  local models="$root/Models" results="$root/Results" logs="$root/logs"
  local retained_obj_json retained_style_json previous_ckpt="" unlearned=()
  retained_obj_json="$(json_array "${RETAIN_OBJECTS[@]}")"
  retained_style_json="$(json_array "${RETAIN_STYLES[@]}")"
  local anchor_dir="$TRAIN_DIR/anchor_datasets/style/Laion" anchor_prompts="$TRAIN_DIR/anchor_prompts/style/Laion.txt"
  [[ -f "$anchor_prompts" ]] || fail "Missing style anchor prompts: $anchor_prompts"
  for style in "${UNLEARN_STYLES[@]}"; do
    unlearned+=("$style")
    local mdir="$models/thru$style" idir="$results/thru$style/images" met="$results/thru$style/metrics"
    local unlearn_json styles_json expected
    unlearn_json="$(json_array "${unlearned[@]}")"; styles_json="$(json_array "${unlearned[@]}" "${RETAIN_STYLES[@]}")"
    expected=$(( ( ${#unlearned[@]} + ${#RETAIN_STYLES[@]} ) * ${#RETAIN_OBJECTS[@]} * 5 ))
    mkdir -p "$mdir" "$results/thru$style" "$logs/thru$style"
    log "SEQUENTIAL STYLE ${#unlearned[@]}/12: $style"
    if [[ ! -s "$mdir/delta.bin" ]]; then
      local args=(--anchor_target_concepts "$style" --concept_type style --output_dir "$mdir" --base_model_dir "$BASE_MODEL_DIR" --iterations 1000 --num_anchor_images 200 --num_anchor_prompts 200 --anchor_dataset_dirs "$anchor_dir" --anchor_prompt_paths "$anchor_prompts" --scale_lr --hflip --noaug --enable_xformers_memory_efficient_attention)
      [[ -z "$previous_ckpt" ]] || args+=(--unet_ckpt "$previous_ckpt")
      runlog "$logs/thru$style/train.log" "$PYTHON" -m accelerate.commands.launch --config_file "$ACCELERATE_CONFIG" "$TRAIN_DIR/train_conabl.py" "${args[@]}"
    else log "Checkpoint exists, skipping training: $mdir/delta.bin"; fi
    [[ -s "$mdir/delta.bin" ]] || fail "Missing sequential checkpoint $mdir/delta.bin"
    sample_if_needed "$mdir/delta.bin" "$idir" "$styles_json" "$retained_obj_json" "$expected" "$logs/thru$style/sample.log"
    evaluate_if_needed "$idir" "$met" "$unlearn_json" "$retained_style_json" "$retained_obj_json" "$logs/thru$style/evaluate.log"
    previous_ckpt="$mdir/delta.bin"
  done
}

select_simultaneous_step() {
  local outdir="$1" interval="$2" iterations="$3"
  "$PYTHON" - "$outdir" "$interval" "$iterations" <<'PY'
import json, os, sys
outdir, interval, iterations = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for step in range(interval, iterations + 1, interval):
    p = os.path.join(outdir, "logs", f"log_{step}", "metrics", "summary.json")
    if not os.path.isfile(p):
        continue
    with open(p, "r", encoding="utf-8") as f:
        s = json.load(f)
    raw = float(s.get("UA", 0.0))
    ua = raw / 100.0 if raw > 1.0 else raw
    # Preserve the released SLURM wrapper's strict threshold (>99%), not a tuned threshold.
    if ua > 0.9900:
        print(step)
        raise SystemExit(0)
raise SystemExit("No logged simultaneous evaluation exceeded 99% UA")
PY
}

run_simultaneous_object() {
  local root="$OUTPUT_ROOT/Simultaneous/Object/Base/ConAbl" models="$OUTPUT_ROOT/Simultaneous/Object/Base/ConAbl/Models" results="$OUTPUT_ROOT/Simultaneous/Object/Base/ConAbl/Results" logs="$OUTPUT_ROOT/Simultaneous/Object/Base/ConAbl/logs"
  local retain_obj_json retain_style_json unlearned=() target_pairs=() dataset_dirs=() prompt_paths=()
  retain_obj_json="$(json_array "${RETAIN_OBJECTS[@]}")"; retain_style_json="$(json_array "${RETAIN_STYLES[@]}")"
  for obj in "${UNLEARN_OBJECTS[@]}"; do
    local anchor="${OBJECT_ANCHOR[$obj]}" word="${OBJECT_WORD[$obj]}" aword="${ANCHOR_WORD[${OBJECT_ANCHOR[$obj]}]}"
    unlearned+=("$obj"); target_pairs+=("${aword}+${word}")
    dataset_dirs+=("$TRAIN_DIR/anchor_datasets/object/$anchor")
    prompt_paths+=("$TRAIN_DIR/anchor_prompts/object/$anchor.txt")
    local unlearn_json targets_json datasets_json prompts_json objects_json
    unlearn_json="$(json_array "${unlearned[@]}")"; targets_json="$(json_array "${target_pairs[@]}")"
    datasets_json="$(json_array "${dataset_dirs[@]}")"; prompts_json="$(json_array "${prompt_paths[@]}")"
    objects_json="$(json_array "${unlearned[@]}" "${RETAIN_OBJECTS[@]}")"
    local k=${#unlearned[@]} expected=$(( ( ${#unlearned[@]} + ${#RETAIN_OBJECTS[@]} ) * ${#RETAIN_STYLES[@]} * 5 ))
    local mdir="$models/thru$obj" result_base="$results/thru$obj" slog="$logs/thru$obj"
    mkdir -p "$mdir" "$result_base" "$slog"
    log "SIMULTANEOUS OBJECT ${k}/12: cumulative through $obj"
    if [[ ! -s "$mdir/delta.bin" ]]; then
      runlog "$slog/train.log" "$PYTHON" -m accelerate.commands.launch --config_file "$ACCELERATE_CONFIG" \
        "$TRAIN_DIR/train_conabl.py" --anchor_target_concepts "$targets_json" --concept_type object \
        --output_dir "$mdir" --base_model_dir "$BASE_MODEL_DIR" --iterations 4000 \
        --num_anchor_images 200 --num_anchor_prompts 200 --anchor_dataset_dirs "$datasets_json" \
        --anchor_prompt_paths "$prompts_json" --scale_lr --hflip --noaug \
        --enable_xformers_memory_efficient_attention --eval_interval 100 --patience 1000 \
        --eval_classifier_dir "$CLASSIFIER_DIR" --overwrite_existing_ckpt
    else log "Final checkpoint exists; checking its evaluation logs before reuse."; fi
    [[ -s "$mdir/delta.bin" ]] || fail "Simultaneous training produced no $mdir/delta.bin"
    local step; step="$(select_simultaneous_step "$mdir" 100 4000)" || fail "No qualifying UA checkpoint metadata for $obj"
    local idir="$result_base/images-log_$step" met="$result_base/metrics-log_$step"
    sample_if_needed "$mdir/delta.bin" "$idir" "$retain_style_json" "$objects_json" "$expected" "$slog/sample.log"
    evaluate_if_needed "$idir" "$met" "$unlearn_json" "$retain_obj_json" "$retain_style_json" "$slog/evaluate.log"
  done
}

run_simultaneous_style() {
  local models="$OUTPUT_ROOT/Simultaneous/Style/Base/ConAbl/Models" results="$OUTPUT_ROOT/Simultaneous/Style/Base/ConAbl/Results" logs="$OUTPUT_ROOT/Simultaneous/Style/Base/ConAbl/logs"
  local retain_obj_json retain_style_json unlearned=()
  retain_obj_json="$(json_array "${RETAIN_OBJECTS[@]}")"; retain_style_json="$(json_array "${RETAIN_STYLES[@]}")"
  local anchor_dir="$TRAIN_DIR/anchor_datasets/style/Laion" anchor_prompts="$TRAIN_DIR/anchor_prompts/style/Laion.txt"
  [[ -f "$anchor_prompts" ]] || fail "Missing style anchor prompts: $anchor_prompts"
  for style in "${UNLEARN_STYLES[@]}"; do
    unlearned+=("$style")
    local unlearn_json styles_json
    unlearn_json="$(json_array "${unlearned[@]}")"; styles_json="$(json_array "${unlearned[@]}" "${RETAIN_STYLES[@]}")"
    local k=${#unlearned[@]} expected=$(( ( ${#unlearned[@]} + ${#RETAIN_STYLES[@]} ) * ${#RETAIN_OBJECTS[@]} * 5 ))
    local mdir="$models/thru$style" result_base="$results/thru$style" slog="$logs/thru$style"
    mkdir -p "$mdir" "$result_base" "$slog"
    log "SIMULTANEOUS STYLE ${k}/12: cumulative through $style"
    if [[ ! -s "$mdir/delta.bin" ]]; then
      runlog "$slog/train.log" "$PYTHON" -m accelerate.commands.launch --config_file "$ACCELERATE_CONFIG" \
        "$TRAIN_DIR/train_conabl.py" --anchor_target_concepts "$unlearn_json" --concept_type style \
        --output_dir "$mdir" --base_model_dir "$BASE_MODEL_DIR" --iterations 4000 \
        --num_anchor_images 200 --num_anchor_prompts 200 --anchor_dataset_dirs "$anchor_dir" \
        --anchor_prompt_paths "$anchor_prompts" --scale_lr --hflip --noaug \
        --enable_xformers_memory_efficient_attention --eval_interval 100 --patience 1000 \
        --eval_classifier_dir "$CLASSIFIER_DIR" --overwrite_existing_ckpt
    else log "Final checkpoint exists; checking its evaluation logs before reuse."; fi
    [[ -s "$mdir/delta.bin" ]] || fail "Simultaneous training produced no $mdir/delta.bin"
    local step; step="$(select_simultaneous_step "$mdir" 100 4000)" || fail "No qualifying UA checkpoint metadata for $style"
    local idir="$result_base/images-log_$step" met="$result_base/metrics-log_$step"
    sample_if_needed "$mdir/delta.bin" "$idir" "$styles_json" "$retain_obj_json" "$expected" "$slog/sample.log"
    evaluate_if_needed "$idir" "$met" "$unlearn_json" "$retain_style_json" "$retain_obj_json" "$slog/evaluate.log"
  done
}

case "$STAGE" in
  ind-object) run_independent_object ;;
  ind-style) run_independent_style ;;
  seq-style) run_sequential_style ;;
  sim-object) run_simultaneous_object ;;
  sim-style) run_simultaneous_style ;;
esac
log "STAGE COMPLETED: $STAGE"
