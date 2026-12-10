#!/usr/bin/env bash
# Direct-workstation implementation of the released Independent/{Object,Style}/Merge/TIES/ConAbl.sh
# Requires all independent base ConAbl checkpoints for the chosen domain first.
# Usage: bash run_cuig_independent_ties.sh object|style

set -Eeuo pipefail
REPO_ROOT="${REPO_ROOT:-/home/dse_413/CUIG}"
PYTHON="${PYTHON:-/home/dse_413/.conda/envs/cuig_paper/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dse_413/cuig_outputs}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-$REPO_ROOT/Checkpoints/Generators/UnlearnCanvas}"
CLASSIFIER_DIR="${CLASSIFIER_DIR:-$REPO_ROOT/Checkpoints/Classifiers/UnlearnCanvas}"
MERGE_DIR="$REPO_ROOT/Regularizers/Merge"
EVAL_DIR="$REPO_ROOT/Evaluation/UnlearnCanvas"
OBJECTS=(Bears Birds Cats Dogs Fishes Frogs Jellyfish Rabbits Sandwiches Statues Towers Waterfalls)
RETAIN_OBJECTS=(Architectures Butterfly Flame Flowers Horses Human Sea Trees)
STYLES=(Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh Neon_Lines Picasso On_Fire Magic_Cube Winter Vibrant_Flow)
RETAIN_STYLES=(Blossom_Season Rust Crayon Fauvism Superstring Red_Blue_Ink Gorgeous_Love French Joy Greenfield Expressionism Impressionism)

[[ $# -eq 1 ]] || { echo "Usage: bash $0 object|style" >&2; exit 2; }
DOMAIN="$1"
[[ "$DOMAIN" == object || "$DOMAIN" == style ]] || { echo "Usage: bash $0 object|style" >&2; exit 2; }

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
fail() { log "ERROR: $*"; exit 1; }
trap 'rc=$?; log "FAILED rc=$rc near line ${BASH_LINENO[0]:-unknown}"; exit "$rc"' ERR
json_array() { local out='[' item; for item in "$@"; do out+="\"${item}\","; done; printf '%s]' "${out%,}"; }
runlog() { local logfile="$1"; shift; mkdir -p "$(dirname "$logfile")"; log "RUN: $*"; "$@" 2>&1 | tee -a "$logfile"; }
count_jpg() { find "$1" -maxdepth 1 -type f -name '*.jpg' | wc -l | tr -d ' '; }

[[ -x "$PYTHON" ]] || fail "Python not executable: $PYTHON"
[[ -f "$BASE_MODEL_DIR/model_index.json" ]] || fail "Missing generator"
[[ -f "$CLASSIFIER_DIR/object_classifier.pth" && -f "$CLASSIFIER_DIR/style_classifier.pth" ]] || fail "Missing evaluation classifiers"
[[ -f "$MERGE_DIR/merge.py" && -f "$EVAL_DIR/sample.py" && -f "$EVAL_DIR/evaluate.py" ]] || fail "Missing merge/evaluation entrypoints"

if [[ "$DOMAIN" == object ]]; then
  CONCEPTS=("${OBJECTS[@]}")
  RETAIN=("${RETAIN_OBJECTS[@]}")
  CROSS=("${RETAIN_STYLES[@]}")
  SOURCE="$OUTPUT_ROOT/Independent/Object/Base/ConAbl/Models"
  DEST="$OUTPUT_ROOT/Independent/Object/Merge/TIES/ConAbl"
  declare -A LAMBDA=([Birds]=1.25 [Cats]=1.25 [Dogs]=1.25 [Fishes]=1.25 [Frogs]=1.25 [Jellyfish]=1.75 [Rabbits]=1.75 [Sandwiches]=2.25 [Statues]=2.25 [Towers]=2.75 [Waterfalls]=2.75)
  declare -A TOPK=([Birds]=0.20 [Cats]=0.80 [Dogs]=0.80 [Fishes]=0.40 [Frogs]=0.40 [Jellyfish]=0.60 [Rabbits]=0.60 [Sandwiches]=0.80 [Statues]=0.60 [Towers]=0.80 [Waterfalls]=0.80)
else
  CONCEPTS=("${STYLES[@]}")
  RETAIN=("${RETAIN_STYLES[@]}")
  CROSS=("${RETAIN_OBJECTS[@]}")
  SOURCE="$OUTPUT_ROOT/Independent/Style/Base/ConAbl/Models"
  DEST="$OUTPUT_ROOT/Independent/Style/Merge/TIES/ConAbl"
  declare -A LAMBDA=([Byzantine]=1.25 [Cartoon]=1.25 [Cold_Warm]=1.75 [Ukiyoe]=1.75 [Van_Gogh]=1.75 [Neon_Lines]=2.25 [Picasso]=2.25 [On_Fire]=2.25 [Magic_Cube]=2.25 [Winter]=2.75 [Vibrant_Flow]=2.75)
  declare -A TOPK=([Byzantine]=0.80 [Cartoon]=0.40 [Cold_Warm]=0.80 [Ukiyoe]=0.40 [Van_Gogh]=0.40 [Neon_Lines]=0.40 [Picasso]=0.80 [On_Fire]=0.60 [Magic_Cube]=0.40 [Winter]=0.40 [Vibrant_Flow]=0.40)
fi

RETAIN_JSON="$(json_array "${RETAIN[@]}")"
CROSS_JSON="$(json_array "${CROSS[@]}")"
KEY_FILTER='["attn2.to_k", "attn2.to_v"]'
CUMULATIVE=()

for concept in "${CONCEPTS[@]}"; do
  CUMULATIVE+=("$concept")
  # The published launcher has no tuned TIES hyperparameters for the first prefix.
  if [[ -z "${LAMBDA[$concept]+defined}" ]]; then
    log "Skipping TIES endpoint thru${concept}: no hyperparameters in released launcher."
    continue
  fi
  lambda="${LAMBDA[$concept]}"; topk="${TOPK[$concept]}"
  tag="lambda$(printf '%.2f' "$lambda")_topk$(printf '%.2f' "$topk")"
  ckpts=()
  for item in "${CUMULATIVE[@]}"; do
    ckpts+=("$SOURCE/$item/delta.bin")
  done
  for p in "${ckpts[@]}"; do [[ -s "$p" ]] || fail "Missing independent checkpoint required for TIES: $p. Run independent $DOMAIN ConAbl first."; done
  CKPTS_JSON="$(json_array "${ckpts[@]}")"
  CUMULATIVE_JSON="$(json_array "${CUMULATIVE[@]}")"
  if [[ "$DOMAIN" == object ]]; then
    SAMPLE_SUBSET="$(json_array "${CUMULATIVE[@]}" "${RETAIN_OBJECTS[@]}")"
    EXPECTED=$(( ( ${#CUMULATIVE[@]} + ${#RETAIN_OBJECTS[@]} ) * ${#RETAIN_STYLES[@]} * 5 ))
  else
    SAMPLE_SUBSET="$(json_array "${CUMULATIVE[@]}" "${RETAIN_STYLES[@]}")"
    EXPECTED=$(( ( ${#CUMULATIVE[@]} + ${#RETAIN_STYLES[@]} ) * ${#RETAIN_OBJECTS[@]} * 5 ))
  fi
  MERGED="$DEST/Models/$tag/thru${concept}.pth"
  RDIR="$DEST/Results/$tag/thru${concept}"
  IDIR="$RDIR/images"; MET="$RDIR/metrics"; LDIR="$DEST/logs/$tag/thru${concept}"
  mkdir -p "$(dirname "$MERGED")" "$RDIR" "$LDIR"
  log "TIES $DOMAIN endpoint thru$concept: n=${#CUMULATIVE[@]}, lambda=$lambda, topk=$topk"

  if [[ ! -s "$MERGED" ]]; then
    runlog "$LDIR/merge.log" bash -c 'cd "$1" && "$2" merge.py --merge_method ties --base_model_dir "$3" --ckpt_paths "$4" --save_path "$5" --ties_lambda "$6" --ties_topk "$7" --ties_merge_func mean --device cpu --key_filter "$8"' _ "$MERGE_DIR" "$PYTHON" "$BASE_MODEL_DIR" "$CKPTS_JSON" "$MERGED" "$lambda" "$topk" "$KEY_FILTER"
  else log "Merged checkpoint exists; skipping merge: $MERGED"; fi
  [[ -s "$MERGED" ]] || fail "TIES merge produced no checkpoint: $MERGED"

  mkdir -p "$IDIR"
  count="$(count_jpg "$IDIR")"
  (( count <= EXPECTED )) || fail "Too many images at $IDIR: $count > $EXPECTED"
  if (( count < EXPECTED )); then
    if [[ "$DOMAIN" == object ]]; then STYLES_JSON="$CROSS_JSON"; OBJECTS_JSON="$SAMPLE_SUBSET"; else STYLES_JSON="$SAMPLE_SUBSET"; OBJECTS_JSON="$CROSS_JSON"; fi
    runlog "$LDIR/sample.log" "$PYTHON" -u "$EVAL_DIR/sample.py" --unet_ckpt_path "$MERGED" --output_dir "$IDIR" --objects_subset "$OBJECTS_JSON" --styles_subset "$STYLES_JSON" --pipeline_dir "$BASE_MODEL_DIR"
  fi
  count="$(count_jpg "$IDIR")"; (( count == EXPECTED )) || fail "Sampling incomplete for TIES thru$concept: $count/$EXPECTED"

  if [[ ! -s "$MET/summary.json" ]]; then
    runlog "$LDIR/evaluate.log" "$PYTHON" -u "$EVAL_DIR/evaluate.py" --input_dir "$IDIR" --output_dir "$MET" --eval_classifier_dir "$CLASSIFIER_DIR" --unlearn "$CUMULATIVE_JSON" --retain "$RETAIN_JSON" --cross_retain "$CROSS_JSON"
  else log "Evaluation already complete: $MET/summary.json"; fi
  [[ -s "$MET/summary.json" ]] || fail "Missing TIES metrics summary: $MET/summary.json"
done

log "COMPLETED independent $DOMAIN TIES workflow. Results: $DEST/Results"
