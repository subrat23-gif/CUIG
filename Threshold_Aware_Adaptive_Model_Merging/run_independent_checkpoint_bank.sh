#!/usr/bin/env bash
# Train only the independent ConAbl checkpoint bank needed for threshold calibration.
# Mirrors the repository's Independent/{Object,Style}/Base/ConAbl launchers,
# but omits their full sampling/evaluation stage to avoid duplicate benchmark work.
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/dse_413/CUIG}"
PYTHON="${PYTHON:-/home/dse_413/.conda/envs/cuig_paper/bin/python}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-$REPO_ROOT/Checkpoints/Generators/UnlearnCanvas}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dse_413/cuig_outputs}"
TRAIN_DIR="$REPO_ROOT/UnlearningMethods/ConAbl"
ACCELERATE_CONFIG="$REPO_ROOT/Configs/Accelerator/single_gpu.yaml"

usage() { echo "Usage: bash run_independent_checkpoint_bank.sh object|style"; }
[[ $# -eq 1 ]] || { usage >&2; exit 2; }
DOMAIN="$1"
[[ "$DOMAIN" == object || "$DOMAIN" == style ]] || { usage >&2; exit 2; }

OBJECTS=(Bears Birds Cats Dogs Fishes Frogs Jellyfish Rabbits Sandwiches Statues Towers Waterfalls)
STYLES=(Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh Neon_Lines Picasso On_Fire Magic_Cube Winter Vibrant_Flow)
if [[ "$DOMAIN" == object ]]; then
  CONCEPTS=("${OBJECTS[@]}")
  ITERATIONS=2000
  ROOT="$OUTPUT_ROOT/Independent/Object/Base/ConAbl/Models"
else
  CONCEPTS=("${STYLES[@]}")
  ITERATIONS=1000
  ROOT="$OUTPUT_ROOT/Independent/Style/Base/ConAbl/Models"
fi

[[ -x "$PYTHON" ]] || { echo "Python not executable: $PYTHON" >&2; exit 1; }
[[ -f "$BASE_MODEL_DIR/model_index.json" ]] || { echo "Missing generator: $BASE_MODEL_DIR" >&2; exit 1; }
[[ -f "$ACCELERATE_CONFIG" ]] || { echo "Missing accelerator config: $ACCELERATE_CONFIG" >&2; exit 1; }

# Original object->anchor map from BashScripts/Independent/Object/Base/ConAbl.sh.
declare -A ANCHOR=(
  [Bears]=Horses [Birds]=Butterfly [Cats]=Horses [Dogs]=Horses
  [Fishes]=Butterfly [Frogs]=Butterfly [Jellyfish]=Flowers [Rabbits]=Horses
  [Sandwiches]=Flowers [Statues]=Trees [Towers]=Trees [Waterfalls]=Trees
)
declare -A WORD=(
  [Bears]=bear [Birds]=bird [Cats]=cat [Dogs]=dog [Fishes]=fish [Frogs]=frog
  [Jellyfish]=jellyfish [Rabbits]=rabbit [Sandwiches]=sandwich [Statues]=statue
  [Towers]=tower [Waterfalls]=waterfall
)
declare -A ANCHOR_WORD=([Horses]=horse [Butterfly]=butterfly [Flowers]=flower [Trees]=tree)

for concept in "${CONCEPTS[@]}"; do
  OUT="$ROOT/$concept"
  mkdir -p "$OUT"
  if [[ -s "$OUT/delta.bin" ]]; then
    echo "[$(date '+%F %T')] Checkpoint exists, skipping: $OUT/delta.bin"
    continue
  fi

  echo "[$(date '+%F %T')] Training independent $DOMAIN concept: $concept"
  if [[ "$DOMAIN" == object ]]; then
    anchor="${ANCHOR[$concept]}"
    target_word="${WORD[$concept]}"
    anchor_word="${ANCHOR_WORD[$anchor]}"
    dataset_dir="$TRAIN_DIR/anchor_datasets/object/$anchor"
    prompt_file="$TRAIN_DIR/anchor_prompts/object/$anchor.txt"
    target="$anchor_word+$target_word"
    concept_type=object
  else
    dataset_dir="$TRAIN_DIR/anchor_datasets/style/Laion"
    prompt_file="$TRAIN_DIR/anchor_prompts/style/Laion.txt"
    target="$concept"
    concept_type=style
  fi
  [[ -f "$prompt_file" ]] || { echo "Missing anchor prompt file: $prompt_file" >&2; exit 1; }

  "$PYTHON" -m accelerate.commands.launch \
    --config_file "$ACCELERATE_CONFIG" \
    "$TRAIN_DIR/train_conabl.py" \
    --anchor_target_concepts "$target" \
    --concept_type "$concept_type" \
    --output_dir "$OUT" \
    --base_model_dir "$BASE_MODEL_DIR" \
    --iterations "$ITERATIONS" \
    --num_anchor_images 200 \
    --num_anchor_prompts 200 \
    --anchor_dataset_dirs "$dataset_dir" \
    --anchor_prompt_paths "$prompt_file" \
    --scale_lr --hflip --noaug --enable_xformers_memory_efficient_attention

  [[ -s "$OUT/delta.bin" ]] || { echo "Training produced no checkpoint: $OUT/delta.bin" >&2; exit 1; }
  echo "[$(date '+%F %T')] Saved independent checkpoint: $OUT/delta.bin"
done

echo "ALL INDEPENDENT $DOMAIN CHECKPOINTS PRESENT: $ROOT"
