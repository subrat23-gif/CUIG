#!/usr/bin/env bash
# Direct-workstation sequential ConAbl + regularizer runner.
# Mirrors released BashScripts/Sequential/{Object,Style}/{Weight,SelFT,Projection,Hybrid}/ConAbl.sh
# Usage: bash run_cuig_sequential_regularizer.sh <object|style> <l1sp|l2sp|selft|projection|hybrid>

set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/dse_413/CUIG}"
PYTHON="${PYTHON:-/home/dse_413/.conda/envs/cuig_paper/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dse_413/cuig_outputs}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-$REPO_ROOT/Checkpoints/Generators/UnlearnCanvas}"
CLASSIFIER_DIR="${CLASSIFIER_DIR:-$REPO_ROOT/Checkpoints/Classifiers/UnlearnCanvas}"
TRAIN_DIR="$REPO_ROOT/UnlearningMethods/ConAbl"
EVAL_DIR="$REPO_ROOT/Evaluation/UnlearnCanvas"
ACCELERATE_CONFIG="$REPO_ROOT/Configs/Accelerator/single_gpu.yaml"

OBJECTS=(Bears Birds Cats Dogs Fishes Frogs Jellyfish Rabbits Sandwiches Statues Towers Waterfalls)
RETAIN_OBJECTS=(Architectures Butterfly Flame Flowers Horses Human Sea Trees)
STYLES=(Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh Neon_Lines Picasso On_Fire Magic_Cube Winter Vibrant_Flow)
RETAIN_STYLES=(Blossom_Season Rust Crayon Fauvism Superstring Red_Blue_Ink Gorgeous_Love French Joy Greenfield Expressionism Impressionism)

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

usage() {
  cat <<'USAGE'
Usage:
  bash run_cuig_sequential_regularizer.sh object l1sp
  bash run_cuig_sequential_regularizer.sh object l2sp
  bash run_cuig_sequential_regularizer.sh object selft
  bash run_cuig_sequential_regularizer.sh object projection
  bash run_cuig_sequential_regularizer.sh object hybrid

  bash run_cuig_sequential_regularizer.sh style l1sp
  bash run_cuig_sequential_regularizer.sh style l2sp
  bash run_cuig_sequential_regularizer.sh style selft
  bash run_cuig_sequential_regularizer.sh style projection
  bash run_cuig_sequential_regularizer.sh style hybrid

Object settings: L1SP=50, L2SP=25000, SelFT top-k=0.05,
Projection=200 prompts, Hybrid=Projection(200)+L1SP(0.75).
Style settings: L1SP=50, L2SP=25000, SelFT top-k=0.05,
Projection uses the Laion anchor prompts, Hybrid=Projection+SelFT(top-k=0.30).
USAGE
}

[[ $# -eq 2 ]] || { usage; exit 2; }
DOMAIN="$1"; METHOD="$2"
[[ "$DOMAIN" == object || "$DOMAIN" == style ]] || { usage; exit 2; }
case "$METHOD" in l1sp|l2sp|selft|projection|hybrid) ;; *) usage; exit 2 ;; esac

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
fail() { log "ERROR: $*"; exit 1; }
trap 'rc=$?; log "FAILED rc=$rc near line ${BASH_LINENO[0]:-unknown}"; exit "$rc"' ERR

[[ -x "$PYTHON" ]] || fail "Python not executable: $PYTHON"
[[ -f "$BASE_MODEL_DIR/model_index.json" ]] || fail "Missing generator: $BASE_MODEL_DIR/model_index.json"
[[ -f "$CLASSIFIER_DIR/object_classifier.pth" && -f "$CLASSIFIER_DIR/style_classifier.pth" ]] || fail "Missing evaluation classifier files"
[[ -f "$ACCELERATE_CONFIG" && -f "$TRAIN_DIR/train_conabl.py" && -f "$EVAL_DIR/sample.py" && -f "$EVAL_DIR/evaluate.py" ]] || fail "Missing CUIG entrypoint/config"

json_array() { local out='[' item; for item in "$@"; do out+="\"${item}\","; done; printf '%s]' "${out%,}"; }
runlog() { local logfile="$1"; shift; mkdir -p "$(dirname "$logfile")"; log "RUN: $*"; "$@" 2>&1 | tee -a "$logfile"; }
count_jpg() { find "$1" -maxdepth 1 -type f -name '*.jpg' | wc -l | tr -d ' '; }

if [[ "$DOMAIN" == object ]]; then
  CONCEPTS=("${OBJECTS[@]}")
  RETAIN=("${RETAIN_OBJECTS[@]}")
  CROSS=("${RETAIN_STYLES[@]}")
  ITERATIONS=2000
  case "$METHOD" in
    l1sp) REL_PATH="Weight/L1SP/50"; REG_ARGS=(--l1sp_weight 50) ;;
    l2sp) REL_PATH="Weight/L2SP/25000"; REG_ARGS=(--l2sp_weight 25000) ;;
    selft) REL_PATH="SelFT/0.05"; REG_ARGS=(--with_selft --selft_topk 0.05) ;;
    projection) REL_PATH="Projection/200"; REG_ARGS=(--with_gradient_projection) ;;
    hybrid) REL_PATH="Hybrid/Projection_L1SP/200_0.75"; REG_ARGS=(--with_gradient_projection --l1sp_weight 0.75) ;;
  esac
  ROOT="$OUTPUT_ROOT/Sequential/Object/$REL_PATH/ConAbl"
  ANCHOR_DATA_ROOT="$TRAIN_DIR/anchor_datasets/object"
  ANCHOR_PROMPT_ROOT="$TRAIN_DIR/anchor_prompts/object"
else
  CONCEPTS=("${STYLES[@]}")
  RETAIN=("${RETAIN_STYLES[@]}")
  CROSS=("${RETAIN_OBJECTS[@]}")
  ITERATIONS=1000
  ANCHOR_DATA_ROOT="$TRAIN_DIR/anchor_datasets/style"
  ANCHOR_PROMPT_ROOT="$TRAIN_DIR/anchor_prompts/style"
  case "$METHOD" in
    l1sp) REL_PATH="Weight/L1SP/50"; REG_ARGS=(--l1sp_weight 50) ;;
    l2sp) REL_PATH="Weight/L2SP/25000"; REG_ARGS=(--l2sp_weight 25000) ;;
    selft) REL_PATH="SelFT/0.05"; REG_ARGS=(--with_selft --selft_topk 0.05) ;;
    projection) REL_PATH="Projection/200"; REG_ARGS=(--with_gradient_projection) ;;
    hybrid) REL_PATH="Hybrid/Projection_SelFT/200_0.30"; REG_ARGS=(--with_gradient_projection --with_selft --selft_topk 0.30) ;;
  esac
  ROOT="$OUTPUT_ROOT/Sequential/Style/$REL_PATH/ConAbl"
fi

MODELS="$ROOT/Models"; RESULTS="$ROOT/Results"; LOGS="$ROOT/logs"
mkdir -p "$MODELS" "$RESULTS" "$LOGS"

RETAIN_JSON="$(json_array "${RETAIN[@]}")"
CROSS_JSON="$(json_array "${CROSS[@]}")"
UNLEARNED=()
PREVIOUS_CKPT=""

log "Starting sequential $DOMAIN ConAbl + $METHOD"
log "Root: $ROOT"
log "Concepts: ${CONCEPTS[*]}"

for idx in "${!CONCEPTS[@]}"; do
  concept="${CONCEPTS[$idx]}"
  PRIOR_UNLEARNED=("${UNLEARNED[@]}")
  UNLEARNED+=("$concept")
  UNLEARN_JSON="$(json_array "${UNLEARNED[@]}")"
  if [[ "$DOMAIN" == object ]]; then
    anchor="${OBJECT_ANCHOR[$concept]}"
    anchor_word="${ANCHOR_WORD[$anchor]}"
    target_word="${OBJECT_WORD[$concept]}"
    [[ -n "$anchor" && -n "$anchor_word" && -n "$target_word" ]] || fail "Missing object mapping for $concept"
    ANCHOR_TARGET="${anchor_word}+${target_word}"
    DATASET_DIR="$ANCHOR_DATA_ROOT/$anchor"
    PROMPT_PATH="$ANCHOR_PROMPT_ROOT/$anchor.txt"
    SAMPLE_OBJECTS="$(json_array "${UNLEARNED[@]}" "${RETAIN_OBJECTS[@]}")"
    SAMPLE_STYLES="$CROSS_JSON"
    EXPECTED=$(( ( ${#UNLEARNED[@]} + ${#RETAIN_OBJECTS[@]} ) * ${#RETAIN_STYLES[@]} * 5 ))
  else
    ANCHOR_TARGET="$concept"
    DATASET_DIR="$ANCHOR_DATA_ROOT/Laion"
    PROMPT_PATH="$ANCHOR_PROMPT_ROOT/Laion.txt"
    SAMPLE_STYLES="$(json_array "${UNLEARNED[@]}" "${RETAIN_STYLES[@]}")"
    SAMPLE_OBJECTS="$CROSS_JSON"
    EXPECTED=$(( ( ${#UNLEARNED[@]} + ${#RETAIN_STYLES[@]} ) * ${#RETAIN_OBJECTS[@]} * 5 ))
  fi
  [[ -f "$PROMPT_PATH" ]] || fail "Missing anchor prompt file: $PROMPT_PATH"

  MDIR="$MODELS/thru$concept"; RDIR="$RESULTS/thru$concept"
  IDIR="$RDIR/images"; MET="$RDIR/metrics"; LDIR="$LOGS/thru$concept"
  mkdir -p "$MDIR" "$IDIR" "$MET" "$LDIR"
  log "========== $DOMAIN $METHOD request $((idx+1))/12: $concept =========="

  if [[ ! -s "$MDIR/delta.bin" ]]; then
    ARGS=(--anchor_target_concepts "$ANCHOR_TARGET" --concept_type "$DOMAIN" --output_dir "$MDIR" --base_model_dir "$BASE_MODEL_DIR" --iterations "$ITERATIONS" --num_anchor_images 200 --num_anchor_prompts 200 --anchor_dataset_dirs "$DATASET_DIR" --anchor_prompt_paths "$PROMPT_PATH" --scale_lr --hflip --noaug --enable_xformers_memory_efficient_attention)
    ARGS+=("${REG_ARGS[@]}")
    if [[ -n "$PREVIOUS_CKPT" ]]; then ARGS+=(--unet_ckpt "$PREVIOUS_CKPT"); fi

    # Projection scripts in the released repository differ by domain:
    # object projection generates dual-domain Mistral auxiliary prompts into output_dir/prompts.txt;
    # style projection reuses the Laion anchor prompts as auxiliary preservation prompts.
    if [[ "$METHOD" == projection || "$METHOD" == hybrid ]]; then
      if [[ "$DOMAIN" == object ]]; then
        ARGS+=(--auxiliary_prompts_path "$MDIR/prompts.txt" --previously_unlearned "$(json_array "${PRIOR_UNLEARNED[@]}")" --gradient_projection_num_prompts 200)
      elif [[ "$METHOD" == projection ]]; then
        ARGS+=(--previously_unlearned "$(json_array "${PRIOR_UNLEARNED[@]}")")
      fi
    fi

    runlog "$LDIR/train.log" "$PYTHON" -m accelerate.commands.launch --config_file "$ACCELERATE_CONFIG" "$TRAIN_DIR/train_conabl.py" "${ARGS[@]}"
  else
    log "Checkpoint exists, skipping training: $MDIR/delta.bin"
  fi
  [[ -s "$MDIR/delta.bin" ]] || fail "Missing checkpoint: $MDIR/delta.bin"

  local_count="$(count_jpg "$IDIR")"
  (( local_count <= EXPECTED )) || fail "Too many images in $IDIR ($local_count > $EXPECTED)"
  if (( local_count < EXPECTED )); then
    runlog "$LDIR/sample.log" "$PYTHON" -u "$EVAL_DIR/sample.py" --unet_ckpt_path "$MDIR/delta.bin" --output_dir "$IDIR" --styles_subset "$SAMPLE_STYLES" --objects_subset "$SAMPLE_OBJECTS" --pipeline_dir "$BASE_MODEL_DIR"
  fi
  local_count="$(count_jpg "$IDIR")"
  (( local_count == EXPECTED )) || fail "Sampling incomplete for $concept: $local_count/$EXPECTED"

  if [[ ! -s "$MET/summary.json" ]]; then
    runlog "$LDIR/evaluate.log" "$PYTHON" -u "$EVAL_DIR/evaluate.py" --input_dir "$IDIR" --output_dir "$MET" --eval_classifier_dir "$CLASSIFIER_DIR" --unlearn "$UNLEARN_JSON" --retain "$RETAIN_JSON" --cross_retain "$CROSS_JSON"
  else
    log "Evaluation already completed: $MET/summary.json"
  fi
  [[ -s "$MET/summary.json" ]] || fail "Evaluation summary missing: $MET/summary.json"
  PREVIOUS_CKPT="$MDIR/delta.bin"
done

log "COMPLETED sequential $DOMAIN ConAbl + $METHOD"
log "Results: $RESULTS"
