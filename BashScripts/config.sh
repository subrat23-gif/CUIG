#!/bin/bash

# Configuration for CUIG on prakriti cluster (NAS vivek2)
export CUIG_REPO_ROOT="/nas/vivek2/CUIG"
export CUIG_OUTPUT_ROOT="/nas/vivek2/cuig_outputs"

# SLURM settings for prakriti cluster
export CUIG_SLURM_ACCOUNT="vivek2"
export CUIG_SLURM_CLUSTER="prakriti"
export CUIG_SLURM_PARTITION="gpu"

# Private exports script
export CUIG_PRIVATE_EXPORTS="/nas/vivek2/CUIG/private_exports.sh"

# Model/checkpoint overrides pointing to NAS
export CUIG_UNLEARNCANVAS_GENERATOR_DIR="${CUIG_REPO_ROOT}/Checkpoints/Generators/UnlearnCanvas"
export CUIG_UNLEARNCANVAS_CLASSIFIER_DIR="${CUIG_REPO_ROOT}/Checkpoints/Classifiers/UnlearnCanvas"
export CUIG_CELEBRITY_BASE_MODEL_DIR="CompVis/stable-diffusion-v1-4"
