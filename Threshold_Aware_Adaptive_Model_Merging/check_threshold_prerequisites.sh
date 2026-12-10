#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-/home/dse_413/cuig_outputs}"
for domain in Object Style; do
  if [[ "$domain" == Object ]]; then
    concepts=(Bears Birds Cats Dogs Fishes Frogs Jellyfish Rabbits Sandwiches Statues Towers Waterfalls)
  else
    concepts=(Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh Neon_Lines Picasso On_Fire Magic_Cube Winter Vibrant_Flow)
  fi
  echo "========== $domain independent checkpoints =========="
  missing=0
  for c in "${concepts[@]}"; do
    f="$ROOT/Independent/$domain/Base/ConAbl/Models/$c/delta.bin"
    if [[ -s "$f" ]]; then printf 'OK      %s\n' "$c"; else printf 'MISSING %s\n' "$c"; missing=$((missing+1)); fi
  done
  echo "Missing checkpoints: $missing"
done
