# Full object-domain Threshold-Aware Adaptive TIES (TAAM)

This runner extends the successful Bears+Birds TIES-aware pilot to the full 12-concept object continual-unlearning sequence.

## Important methodological choice

The released `BashScripts/Independent/Object/Merge/TIES/ConAbl.sh` uses endpoint-specific TIES settings:

| Endpoint | Baseline lambda | top-k |
|---|---:|---:|
| Birds | 1.25 | 0.20 |
| Cats | 1.25 | 0.80 |
| Dogs | 1.25 | 0.80 |
| Fishes | 1.25 | 0.40 |
| Frogs | 1.25 | 0.40 |
| Jellyfish | 1.75 | 0.60 |
| Rabbits | 1.75 | 0.60 |
| Sandwiches | 2.25 | 0.80 |
| Statues | 2.25 | 0.60 |
| Towers | 2.75 | 0.80 |
| Waterfalls | 2.75 | 0.80 |

Consequently, a concept's single-task TIES-aware lambda threshold must be calibrated separately for each top-k used by a cumulative endpoint. Reusing a top-k=0.20 threshold at an endpoint merged with top-k=0.80 would not match the TIES operation being evaluated. The runner therefore calibrates all 12 independent task vectors at each unique top-k (0.20, 0.40, 0.60, 0.80), then selects the threshold table corresponding to the current endpoint's top-k.

The already-completed Bears and Birds pilot thresholds at top-k=0.20 are reused only after validating their metadata. All remaining concept/top-k combinations are calibrated with the same official TIES function and the existing `ties_aware_threshold_sweep.py`.

## Prerequisites

1. The 12 independent object checkpoints must exist at:
   `/home/dse_413/cuig_outputs/Independent/Object/Base/ConAbl/Models/<Concept>/delta.bin`
2. `task_1/ties_aware_threshold_sweep.py` from the earlier pilot must be present.
3. `Evaluation/UnlearnCanvas/evaluate.py` must use `timm.create_model(..., pretrained=False)` (local classifier checkpoints are then loaded) and the existing filename parser fix `os.path.basename(img_path)`.
4. Do not run another CUIG GPU job simultaneously.
5. Keep the original `ThresholdAwareMerging/Object/OriginalTIES` directory; it is reused only when its image count, metrics, and merge metadata match the released endpoint lambda/top-k settings.

## Install

Place both files in `/home/dse_413/CUIG/task_1/`:

- `run_taam_full_object.sh`
- `taam_full_object_merge_eval.py`

Then:

```bash
cd /home/dse_413/CUIG/task_1
chmod +x run_taam_full_object.sh taam_full_object_merge_eval.py
bash -n run_taam_full_object.sh
/home/dse_413/.conda/envs/cuig_paper/bin/python -m py_compile taam_full_object_merge_eval.py
```

## Run detached

Create the output directory *before* redirecting nohup output:

```bash
mkdir -p /home/dse_413/cuig_outputs/ThresholdAwareMerging/logs
nohup bash /home/dse_413/CUIG/task_1/run_taam_full_object.sh \
  > /home/dse_413/cuig_outputs/ThresholdAwareMerging/logs/taam_full_object.master.log 2>&1 < /dev/null &
echo $! > /home/dse_413/cuig_outputs/ThresholdAwareMerging/logs/taam_full_object.pid
```

The script performs threshold calibration for all concept/top-k pairs and then builds/evaluates Original TIES and Threshold-Adaptive TIES for cumulative endpoints 2 through 12.

## Monitoring

```bash
tail -f /home/dse_413/cuig_outputs/ThresholdAwareMerging/logs/taam_full_object.master.log
```

Threshold calibration outputs:

`ThresholdAwareMerging/TIESAwareThresholdSweepsByTopK/topk_0p20/Object/thresholds.json`

(and `topk_0p40`, `topk_0p60`, `topk_0p80`).

Merged outputs and comparisons:

`ThresholdAwareMerging/Object/TIESAwareFullV2/`

- `OriginalTIES/thru*/`
- `TIESAwareAdaptiveTIES_v2/thru*/`
- `thru*_comparison.json`
- `full_object_comparison.json`

## Important

This is a research extension, not part of the original paper's code. The baseline is the repository's released TIES implementation and endpoint hyperparameters. Adaptive coefficients are calibrated by single-task TIES sweeps at the same top-k as the respective cumulative endpoint; cumulative merged models are then evaluated independently. Single-task thresholds do not mathematically guarantee multi-task erasure after sign resolution and disjoint averaging.

The sweep can be computationally expensive: it may evaluate up to 12 concepts × 4 top-k settings, each across multiple lambda values and 60 images per object coefficient point. The runner reuses validated Bears/Birds top-k=0.20 pilot results and resumes completed threshold JSON results, but do not expect this to finish instantly.
