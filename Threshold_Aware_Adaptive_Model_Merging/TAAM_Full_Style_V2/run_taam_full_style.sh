#!/usr/bin/env bash
# Full Style-domain TIES-aware TAAM V2. Uses official TIES code and endpoint maps.
set -Eeuo pipefail
REPO_ROOT="${REPO_ROOT:-/home/dse_413/CUIG}"
TASK_DIR="${TASK_DIR:-$REPO_ROOT/task_1}"
PYTHON="${PYTHON:-/home/dse_413/.conda/envs/cuig_paper/bin/python}"
INDEPENDENT_ROOT="${INDEPENDENT_ROOT:-/home/dse_413/cuig_outputs/Independent}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dse_413/cuig_outputs/ThresholdAwareMerging}"
SWEEP="$TASK_DIR/ties_aware_threshold_sweep.py"
MERGE_EVAL="$TASK_DIR/taam_full_style_merge_eval.py"
BASE="$REPO_ROOT/Checkpoints/Generators/UnlearnCanvas"
CLASSIFIERS="$REPO_ROOT/Checkpoints/Classifiers/UnlearnCanvas"
EVAL="$REPO_ROOT/Evaluation/UnlearnCanvas"
THRESHOLD_ROOT="$OUTPUT_ROOT/TIESAwareThresholdSweepsByTopK"
FINAL_ROOT="$OUTPUT_ROOT/Style/TIESAwareFullV2"
LOG_ROOT="$OUTPUT_ROOT/logs/TAAMFullStyle"
STYLES=(Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh Neon_Lines Picasso On_Fire Magic_Cube Winter Vibrant_Flow)
TOPKS=(0.40 0.60 0.80)
fail(){ echo "ERROR: $*" >&2; exit 1; }
[[ -x "$PYTHON" ]] || fail "Python not executable: $PYTHON"
[[ -f "$SWEEP" && -f "$MERGE_EVAL" ]] || fail "Missing threshold/merge Python scripts"
[[ -f "$BASE/model_index.json" ]] || fail "Missing local generator"
[[ -s "$CLASSIFIERS/style_classifier.pth" && -s "$CLASSIFIERS/object_classifier.pth" ]] || fail "Missing local classifier checkpoints"
[[ -f "$REPO_ROOT/Regularizers/Merge/src/ties.py" ]] || fail "Missing official TIES implementation"
[[ -f "$EVAL/sample.py" && -f "$EVAL/evaluate.py" ]] || fail "Missing evaluator scripts"
grep -q 'pretrained=False' "$EVAL/evaluate.py" || fail "evaluate.py must use pretrained=False"
grep -q 'os.path.basename(img_path)' "$EVAL/evaluate.py" || fail "evaluate.py basename parsing fix missing"
CKPT_ROOT="$INDEPENDENT_ROOT/Style/Base/ConAbl/Models"
missing=()
for c in "${STYLES[@]}"; do [[ -s "$CKPT_ROOT/$c/delta.bin" ]] || missing+=("$CKPT_ROOT/$c/delta.bin"); done
if (( ${#missing[@]} )); then printf 'Missing independent style checkpoints:\n' >&2; printf '  %s\n' "${missing[@]}" >&2; fail "Need all 12 independent Style checkpoints; do not use sequential/simultaneous checkpoints."; fi
mkdir -p "$THRESHOLD_ROOT" "$FINAL_ROOT" "$LOG_ROOT"
if pgrep -af '[t]rain_conabl.py|[s]ample.py|[e]valuate.py|[t]ies_aware_threshold_sweep.py' >/tmp/taam_style_active_jobs.txt; then cat /tmp/taam_style_active_jobs.txt >&2; fail "Another CUIG GPU process is active."; fi
write_manifest(){
 local root="$1" topk="$2"
 "$PYTHON" - "$root/Style" "$topk" <<'PYMAN'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); tk=float(sys.argv[2])
concepts=["Abstractionism","Byzantine","Cartoon","Cold_Warm","Ukiyoe","Van_Gogh","Neon_Lines","Picasso","On_Fire","Magic_Cube","Winter","Vibrant_Flow"]
entries={}
for c in concepts:
 p=root/c/"ties_aware_threshold_result.json"
 if not p.is_file(): raise SystemExit(f"Missing threshold result: {p}")
 d=json.loads(p.read_text())
 if d.get("domain")!="style" or abs(float(d.get("top_k",-1))-tk)>1e-9: raise SystemExit(f"Domain/top-k mismatch: {p}")
 if d.get("threshold_reached") is not True or d.get("threshold_lambda") is None: raise SystemExit(f"99% UA threshold not reached: {c}, top-k={tk}; inspect result before expanding alpha range")
 if float(d.get("target_ua",0))<99: raise SystemExit(f"Target UA below 99%: {p}")
 entries[c]={"threshold_alpha":float(d["threshold_lambda"]),"threshold_reached":True,"target_ua":float(d["target_ua"]),"top_k":tk,"result_file":str(p)}
payload={"domain":"style","calibration":"single-task official TIES path; top-k matched to endpoint","thresholds":entries}
out=root/"thresholds.json"; tmp=out.with_suffix(".json.tmp"); tmp.write_text(json.dumps(payload,indent=2)+"\n"); tmp.replace(out)
print(f"Verified 12 style thresholds: {out}")
PYMAN
}
for topk in "${TOPKS[@]}"; do
 tag="$(printf '%.2f' "$topk" | sed 's/\./p/')"
 ROOT="$THRESHOLD_ROOT/topk_$tag"
 mkdir -p "$ROOT/Style" "$LOG_ROOT/topk_$tag"
 echo "========== STYLE CALIBRATION top_k=$topk =========="
 for c in "${STYLES[@]}"; do
  result="$ROOT/Style/$c/ties_aware_threshold_result.json"
  if [[ -s "$result" ]] && "$PYTHON" - "$result" "$topk" <<'PYCHECK'
import json,sys
p=json.load(open(sys.argv[1])); tk=float(sys.argv[2])
ok=p.get("domain")=="style" and p.get("threshold_reached") is True and p.get("threshold_lambda") is not None and abs(float(p.get("top_k",-1))-tk)<1e-9 and float(p.get("target_ua",0))>=99
raise SystemExit(0 if ok else 1)
PYCHECK
  then echo "Reusing validated threshold: $c top_k=$topk"; continue; fi
  log="$LOG_ROOT/topk_$tag/$c.log"
  "$PYTHON" -u "$SWEEP" --repo-root "$REPO_ROOT" --base-model-dir "$BASE" --classifier-dir "$CLASSIFIERS" --independent-root "$INDEPENDENT_ROOT" --output-root "$ROOT" --domain style --concept "$c" --top-k "$topk" --alpha-min 0 --alpha-max 3 --coarse-step 0.25 --refine-step 0.05 --target-ua 99 --seed 188 288 588 688 888 --device cuda:0 2>&1 | tee "$log"
 done
 write_manifest "$ROOT" "$topk"
done
echo "ALL STYLE TOP-K THRESHOLDS VERIFIED"
if pgrep -af '[t]rain_conabl.py|[s]ample.py|[e]valuate.py|[t]ies_aware_threshold_sweep.py' >/tmp/taam_style_active_jobs.txt; then cat /tmp/taam_style_active_jobs.txt >&2; fail "Another CUIG GPU process active before merge/evaluation"; fi
"$PYTHON" -u "$MERGE_EVAL" --repo-root "$REPO_ROOT" --python "$PYTHON" --independent-root "$INDEPENDENT_ROOT" --threshold-root "$THRESHOLD_ROOT" --output-root "$FINAL_ROOT" --baseline-root "$OUTPUT_ROOT/Style/OriginalTIES" --base-model-dir "$BASE" --classifier-dir "$CLASSIFIERS" --device cuda:0
echo "FULL STYLE TAAM EXPERIMENT COMPLETED"
