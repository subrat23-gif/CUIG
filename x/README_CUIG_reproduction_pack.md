# CUIG reproduction pack — workstation / no SLURM

These scripts are direct-workstation adaptations of the experiment launchers in the uploaded CUIG repository. They replace `sbatch`/SLURM with local `python -m accelerate.commands.launch`. The experiment order, concept lists, anchors, iteration counts, sampler defaults, evaluation subsets, regularizer flags, and TIES settings are copied from the repository launchers.

## Fixed local paths

Defaults assume the user's workstation layout:

- Repo: `/home/dse_413/CUIG`
- Python: `/home/dse_413/.conda/envs/cuig_paper/bin/python`
- Generator: `/home/dse_413/CUIG/Checkpoints/Generators/UnlearnCanvas`
- Classifiers: `/home/dse_413/CUIG/Checkpoints/Classifiers/UnlearnCanvas`
- Outputs: `/home/dse_413/cuig_outputs`

Override `REPO_ROOT`, `PYTHON`, `OUTPUT_ROOT`, `BASE_MODEL_DIR`, or `CLASSIFIER_DIR` in the environment if your paths differ.

## Transfer to the workstation

Copy these files into `/home/dse_413/CUIG/`:

- `run_cuig_base_experiment.sh`
- `run_cuig_sequential_regularizer.sh`
- `run_cuig_independent_ties.sh`
- `collect_cuig_metrics.py`

Then:

```bash
cd /home/dse_413/CUIG
chmod +x run_cuig_*.sh collect_cuig_metrics.py
bash -n run_cuig_base_experiment.sh
bash -n run_cuig_sequential_regularizer.sh
bash -n run_cuig_independent_ties.sh
```

## Recommended run order

Only run **one GPU job at a time** on the RTX 4070. Do not launch the next stage while `pgrep -af 'train_conabl.py|sample.py|evaluate.py|merge.py'` shows a previous stage still using the GPU.

### Phase A — base ConAbl experiments

The sequential object/base run is already completed by the user. Continue with:

1. Simultaneous Object Base ConAbl (Figure 3b):

```bash
nohup bash /home/dse_413/CUIG/run_cuig_base_experiment.sh sim-object \
  > /home/dse_413/cuig_outputs/sim_object_conabl.master.log 2>&1 < /dev/null &
echo $! > /home/dse_413/cuig_outputs/sim_object_conabl.pid
```

2. Sequential Style Base ConAbl (Figure 3a):

```bash
nohup bash /home/dse_413/CUIG/run_cuig_base_experiment.sh seq-style \
  > /home/dse_413/cuig_outputs/seq_style_conabl.master.log 2>&1 < /dev/null &
echo $! > /home/dse_413/cuig_outputs/seq_style_conabl.pid
```

3. Simultaneous Style Base ConAbl (Figure 3a):

```bash
nohup bash /home/dse_413/CUIG/run_cuig_base_experiment.sh sim-style \
  > /home/dse_413/cuig_outputs/sim_style_conabl.master.log 2>&1 < /dev/null &
echo $! > /home/dse_413/cuig_outputs/sim_style_conabl.pid
```

4. Independent Object Base ConAbl (Figure 4 inputs; reuses any complete Bears result):

```bash
nohup bash /home/dse_413/CUIG/run_cuig_base_experiment.sh ind-object \
  > /home/dse_413/cuig_outputs/ind_object_conabl.master.log 2>&1 < /dev/null &
echo $! > /home/dse_413/cuig_outputs/ind_object_conabl.pid
```

5. Independent Style Base ConAbl (Figure 4 inputs):

```bash
nohup bash /home/dse_413/CUIG/run_cuig_base_experiment.sh ind-style \
  > /home/dse_413/cuig_outputs/ind_style_conabl.master.log 2>&1 < /dev/null &
echo $! > /home/dse_413/cuig_outputs/ind_style_conabl.pid
```

### Phase B — sequential regularizers

Each call runs all 12 concepts in one domain sequentially, chaining the previous checkpoint. Run each call only after the previous one has finished.

Object experiments:

```bash
nohup bash /home/dse_413/CUIG/run_cuig_sequential_regularizer.sh object l1sp > /home/dse_413/cuig_outputs/object_l1sp.log 2>&1 < /dev/null &
nohup bash /home/dse_413/CUIG/run_cuig_sequential_regularizer.sh object l2sp > /home/dse_413/cuig_outputs/object_l2sp.log 2>&1 < /dev/null &
nohup bash /home/dse_413/CUIG/run_cuig_sequential_regularizer.sh object selft > /home/dse_413/cuig_outputs/object_selft.log 2>&1 < /dev/null &
nohup bash /home/dse_413/CUIG/run_cuig_sequential_regularizer.sh object projection > /home/dse_413/cuig_outputs/object_projection.log 2>&1 < /dev/null &
nohup bash /home/dse_413/CUIG/run_cuig_sequential_regularizer.sh object hybrid > /home/dse_413/cuig_outputs/object_hybrid.log 2>&1 < /dev/null &
```

Style experiments:

```bash
nohup bash /home/dse_413/CUIG/run_cuig_sequential_regularizer.sh style l1sp > /home/dse_413/cuig_outputs/style_l1sp.log 2>&1 < /dev/null &
nohup bash /home/dse_413/CUIG/run_cuig_sequential_regularizer.sh style l2sp > /home/dse_413/cuig_outputs/style_l2sp.log 2>&1 < /dev/null &
nohup bash /home/dse_413/CUIG/run_cuig_sequential_regularizer.sh style selft > /home/dse_413/cuig_outputs/style_selft.log 2>&1 < /dev/null &
nohup bash /home/dse_413/CUIG/run_cuig_sequential_regularizer.sh style projection > /home/dse_413/cuig_outputs/style_projection.log 2>&1 < /dev/null &
nohup bash /home/dse_413/CUIG/run_cuig_sequential_regularizer.sh style hybrid > /home/dse_413/cuig_outputs/style_hybrid.log 2>&1 < /dev/null &
```

**Important:** the commands above are an ordered queue, not commands to paste and run together. Start one, wait for completion, then start the next. Object `projection` and object `hybrid` follow the repository's default `mistral` auxiliary-prompt generator (Mistral-7B-Instruct-v0.3) unless cached. This may download a large model and use substantial VRAM during prompt generation. Style projection reuses the Laion anchor prompts, as in the source launcher.

### Phase C — independent TIES merging

These require all 12 independent Base ConAbl checkpoints in the corresponding domain:

```bash
nohup bash /home/dse_413/CUIG/run_cuig_independent_ties.sh object \
  > /home/dse_413/cuig_outputs/ind_object_ties.master.log 2>&1 < /dev/null &
```

After object TIES finishes:

```bash
nohup bash /home/dse_413/CUIG/run_cuig_independent_ties.sh style \
  > /home/dse_413/cuig_outputs/ind_style_ties.master.log 2>&1 < /dev/null &
```

The released launcher skips the first cumulative endpoint because it has no TIES lambda/top-k pair defined for Bears (object) or Abstractionism (style). TIES uses CPU for merging and GPU for sampling.

## Monitoring

```bash
# List active experiment processes
pgrep -af 'run_cuig_|train_conabl.py|sample.py|evaluate.py|merge.py'

# Follow one master log
tail -f /home/dse_413/cuig_outputs/sim_object_conabl.master.log

# Check GPU load
nvidia-smi
```

A non-empty PID file alone does not prove a job is running; always inspect with `ps -p PID` or `pgrep`.

## Metric collection

After stages finish:

```bash
/home/dse_413/.conda/envs/cuig_paper/bin/python \
  /home/dse_413/CUIG/collect_cuig_metrics.py \
  --root /home/dse_413/cuig_outputs \
  --out /home/dse_413/cuig_outputs/reproduction_metrics.csv
```

## Scope and limitations

This pack automates repository-defined ConAbl base, sequential regularizer, and independent TIES workflows for UnlearnCanvas Object/Style experiments. It does **not** claim to reproduce all supplementary analyses (parameter-drift plots, semantic-similarity correlations, cross-attention K/V analyses, curvature approximations, or the SculpMem/Celebrity/SDXL appendix experiments). Those require separate analysis code and/or additional datasets, models, and evaluation environments. We should implement those after the core runs produce their checkpoints and metrics.
