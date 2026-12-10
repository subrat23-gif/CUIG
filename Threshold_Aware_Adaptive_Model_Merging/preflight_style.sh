#!/usr/bin/env bash
set -Eeuo pipefail
REPO=/home/dse_413/CUIG
PY=/home/dse_413/.conda/envs/cuig_paper/bin/python
CK=/home/dse_413/cuig_outputs/Independent/Style/Base/ConAbl/Models
STYLES=(Abstractionism Byzantine Cartoon Cold_Warm Ukiyoe Van_Gogh Neon_Lines Picasso On_Fire Magic_Cube Winter Vibrant_Flow)
missing=0
for c in "${STYLES[@]}"; do f="$CK/$c/delta.bin"; if [[ -s "$f" ]]; then echo "FOUND $c $(stat -c%s "$f") bytes"; else echo "MISSING $f"; missing=1; fi; done
(( missing == 0 )) || { echo "STOP: independent Style checkpoint bank incomplete"; exit 1; }
for f in "$REPO/Checkpoints/Generators/UnlearnCanvas/model_index.json" "$REPO/Checkpoints/Classifiers/UnlearnCanvas/style_classifier.pth" "$REPO/Checkpoints/Classifiers/UnlearnCanvas/object_classifier.pth" "$REPO/Regularizers/Merge/src/ties.py" "$REPO/Evaluation/UnlearnCanvas/sample.py" "$REPO/Evaluation/UnlearnCanvas/evaluate.py" "$REPO/task_1/ties_aware_threshold_sweep.py" "$REPO/task_1/taam_full_style_merge_eval.py"; do [[ -s "$f" ]] || { echo "MISSING $f"; exit 1; }; done
grep -q 'pretrained=False' "$REPO/Evaluation/UnlearnCanvas/evaluate.py"
grep -q 'os.path.basename(img_path)' "$REPO/Evaluation/UnlearnCanvas/evaluate.py"
"$PY" - <<'PYCHK'
import torch,diffusers,transformers,timm
print("torch",torch.__version__,"cuda",torch.version.cuda,"available",torch.cuda.is_available())
if torch.cuda.is_available(): print(torch.cuda.get_device_name(0))
print("diffusers",diffusers.__version__,"transformers",transformers.__version__,"timm",timm.__version__)
PYCHK
echo "PREFLIGHT PASSED; no GPU experiment launched"
