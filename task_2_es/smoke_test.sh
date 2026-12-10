#!/usr/bin/env bash
# 8-iteration check on the first concept. Saves nothing. Run BEFORE the long job.
set -Eeuo pipefail
REPO_ROOT="${REPO_ROOT:-/home/dse_413/CUIG}"
PYTHON="${PYTHON:-/home/dse_413/.conda/envs/cuig_paper/bin/python}"
OUT="${OUT:-/home/dse_413/cuig_outputs/AdaptiveAnchor_v2}"
DOMAIN="${DOMAIN:-object}"
D="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT/$(echo ${DOMAIN^})"
"$PYTHON" "$D/anchor_assignment.py" --repo-root "$REPO_ROOT" --domain "$DOMAIN" --output-root "$OUT" --device cpu
"$PYTHON" "$D/train_adaptive_conabl.py" --repo-root "$REPO_ROOT" --domain "$DOMAIN" \
  --anchor-assignment "$OUT/${DOMAIN^}/shared_anchor_assignment.json" \
  --output-root "$OUT/${DOMAIN^}/Smoke" --dynamic-adaptive --smoke-steps 8
