# TAAM — Full Style V2

This is the Style-domain counterpart to the completed Object V2 experiment.

## Exact released Style TIES endpoint configuration

| Endpoint | lambda | top-k |
|---|---:|---:|
| Byzantine | 1.25 | 0.80 |
| Cartoon | 1.25 | 0.40 |
| Cold_Warm | 1.75 | 0.80 |
| Ukiyoe | 1.75 | 0.40 |
| Van_Gogh | 1.75 | 0.40 |
| Neon_Lines | 2.25 | 0.40 |
| Picasso | 2.25 | 0.80 |
| On_Fire | 2.25 | 0.60 |
| Magic_Cube | 2.25 | 0.40 |
| Winter | 2.75 | 0.40 |
| Vibrant_Flow | 2.75 | 0.40 |

Abstractionism is the first cumulative concept, but the released TIES launcher defines no baseline lambda/top-k for that first prefix. As in the original Object comparison, evaluation starts at the second prefix, thruByzantine.

## Calibration

All 12 independent Style task vectors are calibrated at each top-k used by the endpoints: 0.40, 0.60, 0.80. Each sweep uses the existing `ties_aware_threshold_sweep.py`, official TIES implementation, five seeds (188, 288, 588, 688, 888), 99% target UA, alpha 0..3, coarse 0.25 and refinement 0.05. A threshold that fails to reach 99% causes the runner to stop; do not fabricate one.

Style calibration samples 5 seeds x 8 retained objects = 40 images per coefficient.

## Prerequisites

All independent Style checkpoints must exist at `/home/dse_413/cuig_outputs/Independent/Style/Base/ConAbl/Models/<Style>/delta.bin`. Do not substitute sequential or simultaneous checkpoints. `evaluate.py` must contain the existing `pretrained=False` and `os.path.basename(img_path)` fixes. Only one GPU-intensive CUIG process may run at a time.

## Install and validate

Copy these files to `/home/dse_413/CUIG/task_1/`:
- `taam_full_style_merge_eval.py`
- `run_taam_full_style.sh`
- `preflight_style.sh`

Then run:
```bash
cd /home/dse_413/CUIG/task_1
chmod +x run_taam_full_style.sh preflight_style.sh
/home/dse_413/.conda/envs/cuig_paper/bin/python -m py_compile taam_full_style_merge_eval.py
bash -n run_taam_full_style.sh
bash -n preflight_style.sh
bash preflight_style.sh
```

## Launch
```bash
mkdir -p /home/dse_413/cuig_outputs/ThresholdAwareMerging/logs
nohup bash /home/dse_413/CUIG/task_1/run_taam_full_style.sh \
  > /home/dse_413/cuig_outputs/ThresholdAwareMerging/logs/taam_full_style.master.log 2>&1 < /dev/null &
echo $! > /home/dse_413/cuig_outputs/ThresholdAwareMerging/logs/taam_full_style.pid
```

Monitor with `tail -f /home/dse_413/cuig_outputs/ThresholdAwareMerging/logs/taam_full_style.master.log`.

## Outputs
- Thresholds: `ThresholdAwareMerging/TIESAwareThresholdSweepsByTopK/topk_0p40/Style/` and corresponding `topk_0p60`, `topk_0p80`.
- Merged comparison: `ThresholdAwareMerging/Style/TIESAwareFullV2/full_style_comparison.json`.

The method is a research extension. Single-task TIES-aware thresholds are measured at the same top-k as each endpoint, but do not mathematically guarantee cumulative erasure after multi-task sign resolution/disjoint averaging. Report all measured outcomes honestly.
