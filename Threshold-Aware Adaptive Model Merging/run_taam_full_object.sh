#!/usr/bin/env bash
# Full 12-concept object TAAM reproduction, using top-k-matched TIES-aware thresholds.
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/dse_413/CUIG}"
TASK_DIR="${TASK_DIR:-$REPO_ROOT/task_1}"
PYTHON="${PYTHON:-/home/dse_413/.conda/envs/cuig_paper/bin/python}"
INDEPENDENT_ROOT="${INDEPENDENT_ROOT:-/home/dse_413/cuig_outputs/Independent}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dse_413/cuig_outputs/ThresholdAwareMerging}"
THRESHOLD_SWEEP="$TASK_DIR/ties_aware_threshold_sweep.py"
MERGE_EVAL="${MERGE_EVAL:-$TASK_DIR/taam_full_object_merge_eval.py}"
THRESHOLD_ROOT="$OUTPUT_ROOT/TIESAwareThresholdSweepsByTopK"
FINAL_ROOT="$OUTPUT_ROOT/Object/TIESAwareFullV2"
LOG_ROOT="$OUTPUT_ROOT/logs/TAAMFullObject"
BASE_MODEL_DIR="$REPO_ROOT/Checkpoints/Generators/UnlearnCanvas"
CLASSIFIER_DIR="$REPO_ROOT/Checkpoints/Classifiers/UnlearnCanvas"

OBJECTS=(Bears Birds Cats Dogs Fishes Frogs Jellyfish Rabbits Sandwiches Statues Towers Waterfalls)
TOPKS=(0.20 0.40 0.60 0.80)

[[ -x "$PYTHON" ]] || { echo "Python not executable: $PYTHON" >&2; exit 1; }
[[ -f "$THRESHOLD_SWEEP" ]] || { echo "Missing threshold script: $THRESHOLD_SWEEP" >&2; exit 1; }
[[ -f "$MERGE_EVAL" ]] || { echo "Missing merge/eval script: $MERGE_EVAL" >&2; exit 1; }
[[ -f "$BASE_MODEL_DIR/model_index.json" ]] || { echo "Missing local generator: $BASE_MODEL_DIR" >&2; exit 1; }
[[ -s "$CLASSIFIER_DIR/object_classifier.pth" && -s "$CLASSIFIER_DIR/style_classifier.pth" ]] || { echo "Missing classifier checkpoints in $CLASSIFIER_DIR" >&2; exit 1; }

eval_file="$REPO_ROOT/Evaluation/UnlearnCanvas/evaluate.py"
grep -q 'pretrained=False' "$eval_file" || { echo "evaluate.py must use pretrained=False (local classifiers are loaded from .pth)." >&2; exit 1; }
grep -q 'os.path.basename(img_path)' "$eval_file" || { echo "evaluate.py is missing the basename filename parsing fix." >&2; exit 1; }

for c in "${OBJECTS[@]}"; do
  ckpt="$INDEPENDENT_ROOT/Object/Base/ConAbl/Models/$c/delta.bin"
  [[ -s "$ckpt" ]] || { echo "Missing independent checkpoint: $ckpt" >&2; exit 1; }
done

mkdir -p "$THRESHOLD_ROOT" "$FINAL_ROOT" "$LOG_ROOT"

# Do not begin a long GPU sweep while another GPU-heavy CUIG stage is active.
if pgrep -af '[t]rain_conabl.py|[s]ample.py|[e]valuate.py|[t]hreshold_sweep.py' >/tmp/taam_active_gpu_jobs.txt; then
  echo "Another CUIG training/sampling/evaluation/threshold process appears active:" >&2
  cat /tmp/taam_active_gpu_jobs.txt >&2
  echo "Stop/wait for that job before starting this run. No threshold work was started." >&2
  exit 1
fi

# Copy already-completed pilot calibration results for Bears/Birds at top-k=0.20.
# Their metadata is validated before reuse; all other concept/top-k pairs are run below.
PILOT_ROOT="$OUTPUT_ROOT/TIESAwareThresholdSweeps/Object"
PILOT_DEST="$THRESHOLD_ROOT/topk_0p20/Object"
for c in Bears Birds; do
  src="$PILOT_ROOT/$c/ties_aware_threshold_result.json"
  dst_dir="$PILOT_DEST/$c"
  if [[ -s "$src" ]]; then
    mkdir -p "$dst_dir"
    if "$PYTHON" - "$src" <<'PY'
import json, sys
p=json.load(open(sys.argv[1]))
assert p.get("domain") == "object"
assert abs(float(p.get("top_k", -1))-0.20) < 1e-9
assert p.get("threshold_reached") is True and p.get("threshold_lambda") is not None
assert float(p.get("target_ua", 0)) >= 99.0
PY
    then
      cp "$src" "$dst_dir/ties_aware_threshold_result.json"
      src_csv="$PILOT_ROOT/$c/ties_aware_threshold_sweep.csv"
      [[ ! -s "$src_csv" ]] || cp "$src_csv" "$dst_dir/ties_aware_threshold_sweep.csv"
      echo "Reusing validated pilot calibration: $c top_k=0.20"
    else
      echo "Existing pilot threshold not compatible; it will be recalibrated: $c" >&2
    fi
  fi
done

write_manifest() {
  local root="$1" topk="$2"
  "$PYTHON" - "$root/Object" "$topk" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); topk=float(sys.argv[2]); entries={}
concepts=["Bears","Birds","Cats","Dogs","Fishes","Frogs","Jellyfish","Rabbits","Sandwiches","Statues","Towers","Waterfalls"]
for c in concepts:
    p=root/c/"ties_aware_threshold_result.json"
    if not p.is_file():
        raise SystemExit(f"Missing threshold result: {p}")
    d=json.loads(p.read_text())
    if d.get("domain") != "object" or abs(float(d.get("top_k",-1))-topk)>1e-9:
        raise SystemExit(f"Domain/top-k mismatch in {p}")
    if d.get("threshold_reached") is not True or d.get("threshold_lambda") is None:
        raise SystemExit(f"Threshold not reached for {c} at top_k={topk}")
    entries[c]={"threshold_alpha":float(d["threshold_lambda"]),"threshold_reached":True,
                "target_ua":float(d["target_ua"]),"top_k":topk,
                "result_file":str(p)}
payload={"domain":"object","calibration":"single-task released TIES path; calibrated separately for each endpoint top-k","thresholds":entries}
out=root/"thresholds.json"; out.write_text(json.dumps(payload,indent=2)+"\n")
print(f"Validated and wrote {out}")
PY
}

for topk in "${TOPKS[@]}"; do
  tag="$(printf '%.2f' "$topk" | sed 's/\./p/')"
  ROOT="$THRESHOLD_ROOT/topk_$tag"
  mkdir -p "$ROOT/Object" "$LOG_ROOT/topk_$tag"
  echo "========== OBJECT TIES-AWARE THRESHOLDS: top_k=$topk =========="

  for c in "${OBJECTS[@]}"; do
    result="$ROOT/Object/$c/ties_aware_threshold_result.json"
    if [[ -s "$result" ]] && "$PYTHON" - "$result" "$topk" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); tk=float(sys.argv[2])
raise SystemExit(0 if p.get("domain")=="object" and p.get("threshold_reached") is True and p.get("threshold_lambda") is not None and abs(float(p.get("top_k",-1))-tk)<1e-9 and float(p.get("target_ua",0))>=99.0 else 1)
PY
    then
      echo "Skipping completed threshold: $c top_k=$topk"
      continue
    fi

    log="$LOG_ROOT/topk_$tag/${c}.log"
    echo "Calibrating $c at top_k=$topk; log=$log"
    "$PYTHON" -u "$THRESHOLD_SWEEP" \
      --repo-root "$REPO_ROOT" \
      --base-model-dir "$BASE_MODEL_DIR" \
      --classifier-dir "$CLASSIFIER_DIR" \
      --independent-root "$INDEPENDENT_ROOT" \
      --output-root "$ROOT" \
      --domain object \
      --concept "$c" \
      --top-k "$topk" \
      --alpha-min 0.0 --alpha-max 3.0 \
      --coarse-step 0.25 --refine-step 0.05 \
      --target-ua 99.0 \
      --seed 188 288 588 688 888 \
      --device cuda:0 2>&1 | tee "$log"
  done
  write_manifest "$ROOT" "$topk"
done

echo "========== ALL TOP-K-SPECIFIC OBJECT THRESHOLDS VERIFIED =========="

# Prevent concurrent GPU use; caller should run this script detached with nohup.
if pgrep -af '[t]rain_conabl.py|[s]ample.py|[e]valuate.py|[t]hreshold_sweep.py' | grep -v "$$" >/dev/null; then
  echo "Another training/sampling/evaluation/threshold process appears active. Refusing to start merge/evaluation concurrently." >&2
  pgrep -af '[t]rain_conabl.py|[s]ample.py|[e]valuate.py|[t]hreshold_sweep.py' || true
  exit 1
fi

"$PYTHON" -u "$MERGE_EVAL" \
  --repo-root "$REPO_ROOT" \
  --python "$PYTHON" \
  --independent-root "$INDEPENDENT_ROOT" \
  --threshold-root "$THRESHOLD_ROOT" \
  --output-root "$FINAL_ROOT" \
  --baseline-root "$OUTPUT_ROOT/Object/OriginalTIES" \
  --base-model-dir "$BASE_MODEL_DIR" \
  --classifier-dir "$CLASSIFIER_DIR" \
  --device cuda:0

echo "FULL OBJECT TAAM EXPERIMENT COMPLETED"
