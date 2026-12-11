<div align="center">

# CUIG Research Extensions

**Research implementations for continual unlearning in text-to-image diffusion models**

</div>

This repository contains two research tasks developed on top of the official **Continual Unlearning for Text-to-Image Diffusion Models: A Regularization Perspective (CUIG)** codebase.

The tasks investigate (1) threshold-aware adaptive model merging and (2) adaptive anchor assignment for sequential/continual unlearning. The official CUIG framework is the upstream foundation; this repository documents the additional task implementations and experiments.

> **Attribution:** This is an independent research-extension repository, not the official CUIG repository. The original CUIG paper, code, authors, and license remain credited. Preserve all upstream copyright and third-party notices.

## Research tasks

### Task 1 — Threshold-Aware Adaptive Model Merging

Directory: [`Threshold_Aware_Adaptive_Model_Merging/`](Threshold_Aware_Adaptive_Model_Merging/)

#### Motivation

The original CUIG work shows that model merging can provide strong retention in continual unlearning. However, concept erasure can change sharply with the interpolation/merging coefficient: a concept may remain recoverable until a critical coefficient is crossed. A single fixed coefficient may therefore be unsuitable when concepts require different levels of parameter modification.

#### Approach

Threshold-Aware Adaptive Model Merging estimates a concept-specific minimum merging coefficient and uses those thresholds when combining independently unlearned models.

The task implementation includes:
- Sweeping merging coefficients and measuring individual-concept unlearning performance.
- Estimating the minimum coefficient that reaches the configured unlearning-accuracy target for each concept and top-k setting.
- Loading concept-specific thresholds for cumulative merging endpoints.
- Comparing adaptive coefficients against the Original TIES baseline.
- Running continual style- and object-unlearning experiments.
- Recording evaluation metrics and parameter-drift measurements.

The implementation uses TIES merging and the configured top-k pruning level. In the supplied full-merge scripts, the key filter selects cross-attention `attn2.to_k` and `attn2.to_v` parameters. Consequently, the recorded drift values describe that selected parameter subset, not necessarily the entire UNet.

#### Evaluation

The task compares the adaptive strategy with the Original TIES baseline using:
- Unlearning Accuracy (UA).
- In-Domain Retention Accuracy (RA-I).
- Cross-Domain Retention Accuracy (RA-C).
- Parameter drift.

Consult the evaluation implementation for the exact metric keys and definitions used by a particular run.

### Task 2 — Adaptive Anchor Assignment for Continual Unlearning

Directory: [`Adaptive_Anchor_Assignment_for_Continual_Unlearning/`](Adaptive_Anchor_Assignment_for_Continual_Unlearning/)

#### Motivation

The task specification notes that anchor-based unlearning updates are strongly influenced by the selected anchor concept. Assigning several targets to one common anchor can concentrate parameter modifications, while assigning different anchors can distribute updates more broadly.

The objective is to select suitable anchors for incoming unlearning requests while reducing cumulative parameter drift and maintaining effective concept removal.

#### Anchor-selection strategies

The implementation supports comparison of the following strategies:

1. **Shared:** assign a common anchor according to the shared-anchor strategy.
2. **Independent:** select anchors independently for targets using their concept signatures.
3. **AdaptiveStatic:** construct an assignment using semantic similarity, alignment with previously selected directions, and an anchor-load penalty.
4. **Adaptive (dynamic):** select an anchor immediately before each incoming request using the model's current cross-attention key/value weights and the realized updates from earlier requests.

`AdaptiveStatic` is an optional ablation; the main strategy comparison defaults to Shared, Independent, and Adaptive.

#### Dynamic selection

For each incoming target, candidate anchors are scored using:
- **Semantic similarity:** similarity between target and candidate outputs in the selected cross-attention key/value representation.
- **Drift alignment:** alignment of the proposed move with the mean of previously realized update representations.
- **Relative move cost:** the proposed change relative to the current target representation.
- **Anchor load:** a penalty for repeatedly assigning earlier targets to the same anchor.

The dynamic score combines these terms using configurable weights. Candidates below the semantic-similarity floor are filtered when possible; if none pass the floor, the implementation falls back to the highest-semantic-similarity candidate.

The selected anchor is used by the sequential anchor-based unlearning trainer. The training code records per-request information, checkpoints, update vectors, and cumulative drift.

#### Evaluation

The strategy evaluation pipeline compares anchor-assignment methods using:
- Unlearning Accuracy (UA).
- In-Domain Retention Accuracy (RA-I).
- Cross-Domain Retention Accuracy (RA-C).
- Cumulative parameter drift.
- Similarity between parameter updates across sequential requests.
- Anchor usage and assignment diversity.

The orchestration script can evaluate selected sequential endpoints and compute update-vector cosine similarities across requests. The exact seeds, endpoints, training-step counts, and early-stopping settings are configurable; report the values used for each experiment.

## Repository layout

The root repository may contain the official CUIG framework alongside the task-specific directories:

```text
CUIG/
├── Threshold_Aware_Adaptive_Model_Merging/
├── Adaptive_Anchor_Assignment_for_Continual_Unlearning/
├── BashScripts/
├── Configs/
├── Evaluation/
├── Regularizers/
├── UnlearningMethods/
├── collect_cuig_metrics.py
├── generate_subtask*_tables.py
├── run_cuig_*.sh
├── env.yaml
├── README.md
└── LICENSE
```

The precise directory contents depend on the checkout. Keep the task-specific scripts and relevant configuration/documentation in version control. Large checkpoints, datasets, generated images, and machine-specific output directories should generally be stored separately and documented rather than committed to Git.

## Setup

The repository uses the upstream CUIG framework and its model/evaluation assets. If the upstream environment file is present:

```bash
conda env create -f env.yaml
```

Find the environment name declared by the YAML file and activate that environment:

```bash
conda env list
conda activate <environment-name>
```

The task scripts may use default absolute paths from the original compute environment. Update `--repo-root`, model/checkpoint paths, output directories, and Python executable paths for your machine before running them.

Required base-model weights, classifier checkpoints, independently unlearned checkpoints, and datasets are not included in this repository unless explicitly stated. Obtain them through the appropriate upstream project or authorized storage location.

## Running Task 1

Start with the scripts and README files inside `Threshold_Aware_Adaptive_Model_Merging/`. The task includes coefficient/threshold sweeps and full style/object merge-and-evaluation entrypoints.

Before a full run:
1. Check the concept lists and cumulative ordering.
2. Confirm the threshold files exist for every requested concept and top-k value.
3. Confirm the independent concept checkpoints are available.
4. Verify the base generator and evaluation classifier paths.
5. Review the output directory and evaluation cache before reusing results.

Use the run scripts provided in the task directory as the entrypoints. Inspect their arguments before launching; paths and resource settings are environment-specific.

## Running Task 2

The task code is organized around these files:

| File | Purpose |
|---|---|
| `anchor_assignment.py` | Builds candidate pools and computes Shared, Independent, and AdaptiveStatic assignments; includes the dynamic anchor-selection function. |
| `train_adaptive_conabl.py` | Performs sequential anchor-based unlearning and records training/checkpoint/update information. |
| `run_anchor_strategies_eval.py` | Orchestrates strategy runs and evaluates selected sequential endpoints. |
| `run_task2_adaptive_anchor.sh` | Main task launcher. |
| `smoke_test.sh` | Short smoke-test entrypoint. |
| `dry_run_dynamic.py` | CPU-oriented synthetic dry run of the dynamic selection path. |
| `make_report.py` | Builds a report from available experiment outputs. |

Typical entrypoints are:

```bash
# Inspect available options first
python anchor_assignment.py --help
python run_anchor_strategies_eval.py --help

# Example: run the strategy evaluation for the object domain
python run_anchor_strategies_eval.py --domain object

# Example: run the strategy evaluation for the style domain
python run_anchor_strategies_eval.py --domain style
```

These commands are examples based on the supplied scripts' CLI. They require the upstream CUIG repository, base model, classifier assets, and the relevant Python dependencies. Adapt paths and resource settings before execution. A smoke test or dry run is recommended before a full training/evaluation run.

## Reproducibility checklist

For every reported experiment, record:
- Base model and exact checkpoint provenance.
- Concept order, target concepts, candidate-anchor pool, and retained concepts.
- Anchor strategy and all anchor-selection weights/thresholds.
- Merging coefficient, top-k value, and concept-specific threshold table for Task 1.
- Training steps, optimizer/training configuration, and early-stopping settings for Task 2.
- Evaluation seeds, generated sample counts, and evaluated sequential endpoints.
- UA, RA-I, RA-C, cumulative drift, and update-similarity definitions.
- Python, PyTorch, Diffusers, Transformers, CUDA, and hardware versions.
- Whether outputs were freshly generated or loaded from an existing cache.

Metric abbreviations can differ across scripts. Verify the evaluation source before equating JSON keys such as `IRA`/`CRA` with paper terminology such as RA-I/RA-C.

## Upstream project and citation

The tasks build on the official CUIG project:

- **Official repository:** https://github.com/justinhylee135/CUIG
- **Paper:** https://arxiv.org/abs/2511.07970
- **Project page:** https://justinhylee135.github.io/CUIG_Project_Page/

Please cite the original CUIG paper when using its framework:

```bibtex
@inproceedings{lee2026continual,
  title={Continual Unlearning for Text-to-Image Diffusion Models: A Regularization Perspective},
  author={Lee, Justin and Mai, Zheda and Yoo, Jinsu and Fan, Chongyu and Zhang, Cheng and Chao, Wei-Lun},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```

If a separate paper or technical report describes the two research tasks, add its citation here when available. Do not cite the original CUIG paper as the source of these additional task contributions.

## License and attribution

The upstream CUIG repository supplies an MIT License notice with copyright attributed to Justin Lee. Preserve the upstream `LICENSE` and all copyright/license notices in copied or modified upstream files.

The license for newly authored task code must be stated accurately by its author(s). Do not assume that the upstream license automatically establishes authorship or licensing for every new file. See the accompanying licensing notice and check provenance before redistribution.
