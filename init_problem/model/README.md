# Model package

 Run from `init_problem`:

```bash
../special_energy/bin/python -m model.run --epochs 1000 --max-samples 50000
```

The top-level script is a launcher. Everything used by the model is in this folder:

- `data.py`: loads positions, velocities, and energies.
- `model_2D.py`: small score and velocity networks for 2D position samples.
- `model_3D.py`: score and velocity networks for 3D samples and conditional emulation.
- `train.py`: trains the 2D models and records their losses.
- `predict.py`: generates samples, calculates diagnostics, and makes plots.
- `run.py`: connects the files and runs the experiment.
- `run_3D.py`: runs the 3D joint-sample and conditional emulation experiments.

Both models learn the 2D equilibrium distribution of positions `(x, y)` only. Neither receives physical MD time, velocity, or energy. Diffusion also receives its noise level and predicts a score; flow receives its internal transport coordinate and predicts a velocity. These internal coordinates are part of the generative algorithms, not physical trajectory time. Both use the same plots and diagnostics, so no separate prediction script is needed. Generated samples are saved in `init_problem/predictions/`.

All model paths use the shared `DEVICE` selected in `model_2D.py`. Training uses direct PyTorch optimizer loops on that device. The 2D runner keeps its dataset CPU-backed and moves each batch to the selected device; the 3D runner creates state and condition tensors as `float32` on that device. NumPy-backed loading uses `torch.from_numpy` where CPU storage is intentional.

The default 2D results figure is a 2-by-2 layout: potential-energy
distributions, x-position marginal with the potential profile, learned score
(diffusion) or velocity (flow) field, and a Wasserstein-2 scatter comparison.
The Wasserstein panel has no marginal-density side plots. Training-density,
MD-vs-generated-density, and training-trajectory panels are not shown by
default, but remain available with `--results-view`:

```bash
python -m model.run --results-view wasserstein
python -m model.run --results-view trajectory
python -m model.run --results-view legacy
python -m model.predict --checkpoint predictions/path_to_checkpoint.pt \
  --plot results --results-view learned-field
```

The learned-field panel defaults to diffusion's minimum noise scale
(`sigma=0.02`) and flow `tau=0.5`. Pass `--field-tau` to select an internal
time for both model types and for 2D or conditional 3D plots. Flow uses the
value directly; diffusion maps it to
`sigma = sigma_min * (sigma_max / sigma_min)**tau`. Values from 0 to 1 are
accepted. At flow `tau=1`, the analytical target is undefined, so the 2D plot
shows only the learned velocity field.

For example, to plot a flow field at `tau=0.8`:

```bash
python -m model.predict --checkpoint predictions/path_to_checkpoint.pt \
  --plot results --results-view learned-field --field-tau 0.8
```

`--results-view` accepts `summary` (the default 2-by-2), `legacy` (the original
3-by-2 figure), or one full-size panel: `training-density`, `model-density`,
`potential-energy`, `x-marginal`, `learned-field`, `trajectory`, or
`wasserstein`. The option works both while running and when plotting a saved
2D checkpoint. For 2D checkpoint replots, `--wasserstein-samples` controls the
number of evenly spaced points selected from the full archive for W2 (default
1000). Other validation and energy metrics retain their checkpoint holdout
behavior.

When viewing the optional trajectory panel, `--stop-time` limits it to that
physical MD time; it defaults to the end of the data archive. For example, from
`init_problem`:

```bash
python -m model.predict --checkpoint predictions/path_to_checkpoint.pt \
  --plot results --results-view trajectory --stop-time 10
```

Checkpoint loss plots overlay training and validation loss by default. Choose a
single curve with `--loss-curves training` or `--loss-curves validation`, or
keep both with `--loss-curves both`:

```bash
python -m model.predict --checkpoint predictions/path_to_checkpoint.pt --plot loss --loss-curves validation
```

The MD plot uses six panels, including an all-sample count heatmap, selected
trajectory paths, and split time-series views. Existing MD archives only store
samples from burn-in onward, so their pre-burn-in panel explicitly reports that
the requested samples are unavailable; the later panel uses the archive's full
saved `md_time` interval. In new archives, the final panel uses MD step numbers
from the burn-in step through the last saved step; the preceding panel remains
in physical MD time.

The plotted potential is read from the dataset metadata. Older archives without this metadata are identified from their filename (`chain` or `double_well`); unrecognized names raise an error instead of silently plotting the wrong potential. H-barrier plots use the saved ridge amplitude and width.

For chain archives, both runners map only x to `(x % period) / period` before normalization and noise is added. The period is read from the archive's `box_length` metadata; `--period` can explicitly override it. Older archives without this metadata use the legacy default 32. y and physical MD time are unchanged. Generated x values are mapped back to the physical period, and logs identify this input treatment as `fractional_x_v1` and record the selected period. The models' internal diffusion/flow coordinate is named `tau`; `t` refers to physical MD time.

Each new prediction-log entry also records mean marginal and joint histogram Hellinger distances between reference and generated samples. Both range from 0 (matching histograms) to 1 (maximally different); the CSV begins with brief metric definitions. These are logged metrics only and do not alter the existing 2D plots. Sampler settings are included in the log and output filename: diffusion records noise levels and steps per level, while flow records ODE integration steps.

Both `--steps-per-level` and `--ode-steps` default to 50. Diffusion applies that many stochastic score-based correction updates at each noise level (600 updates total with the default 12 noise levels); flow uses that many numerical integration steps to follow its learned velocity field from noise to samples. Neither is a physical MD-time step.

## 3D samples and conditional emulation

The separate 3D runner reads archives with `positions` and `md_time` arrays. For
the condition objective, the archive must also include `initial_positions` (the
MD simulator writes it):

Run the 3D commands from the repository root:

```bash
python -m init_problem.model.run_3D --data path/to/3D_archive.npz --objective joint
python -m init_problem.model.run_3D --data path/to/archive_with_initial_positions.npz --objective condition --model flow
python -m init_problem.model.run_3D --data path/to/archive_with_initial_positions.npz --objective AdaLN
```

`--objective joint` trains diffusion or flow on `(x, y, physical MD time)` samples and learns their joint distribution, not temporal order. `--objective condition` learns position snapshots `(x, y)` conditioned on physical MD time and each trajectory's initial `(x, y)` position by concatenating conditions at the network input. `--objective AdaLN` uses those same conditions to scale and shift normalized hidden features at each layer. Both conditional objectives use all trajectories by default; pass one or more 1-based trajectory numbers with `--trajectory` to select a subset, for example `--trajectory 1 2 3`. The joint objective uses one trajectory. Conditional models generate snapshots for sampled time/initial-position conditions; they do not roll generated states forward as transition models. Generated arrays, a comparison figure, and training loss are saved separately. Non-chain 2D behavior remains unchanged.

Generate a double-well trajectory with an amplitude chosen for a target transition count:

```bash
python -m MD.MD_sim --dimension 3 --n-trajectories 4 --potential double-well --well-width 0.7 --well-separation 2.4 --target-transitions-half 1
```

The integrator advances every MD step but stores one frame every 10 steps (`save_stride=10`); `md_time` records the physical time for each saved frame. The 3D mode stores x, y, and normalized time in `positions`, while `md_time` retains physical time; the condition model uses the physical `md_time` array and the separately saved `initial_positions`.

The MD simulator has one `double-well` potential type. `--well-width W` sets the Gaussian width in both dimensions (default 0.5), while `--well-separation D` sets the center-to-center distance (default 2.0); both are saved with the archive for plotting. Choose an amplitude mode: `--target-transitions-half N` estimates the Gaussian-well amplitude using harmonic TST for N expected transitions in the first half of production, while `--well-amplitude A` sets a fixed amplitude. The width and separation are also used in the TST estimate. The estimated transition count is approximate, not guaranteed. If neither amplitude option is supplied, the amplitude is 3. The amplitude options can also be used with `--potential chain`; chain spacing is controlled by `--n-cells`.

For a chain, `--n-cells` sets the number of repeated cells, with two wells per cell. The default is 8 cells (16 wells) spread over the 16-unit periodic box. For example, use `--potential chain --n-cells 6` for 12 wells. The archive stores its `box_length`, `n_cells`, well width, and double-well separation; the MD plot reads the saved width and separation, defaulting to 0.5 and 2.0 for older archives. Model runners read the chain geometry metadata so the period matches the generated data. Older archives without geometry metadata retain the legacy period-32, 8-cell defaults. New archive names include the Gaussian width and amplitude (rounded to at most two decimal places), and include double-well separation or chain cell count as appropriate.

For the 2D runner and sweep, `--max-samples` defines the candidate window from the start of the selected trajectory. By default, the first `max_samples` frames are used; `--evenly-spaced` instead selects that many frames across the full trajectory. Validation samples are then selected at even intervals within that candidate set, so they do not extend beyond the `max_samples` window. The regular runner reserves 10% for validation by default; sweeps use `--holdout-fraction` of the candidate set. The 3D runner has its own sample-selection behavior. Condition training keeps each selected position paired with its physical time and trajectory's initial position. Diffusion training samples `tau` uniformly from `[1e-6, 1)` and sets `sigma_tau = sigma_min * (sigma_max / sigma_min)**tau`, with `sigma_min=0.02` and `sigma_max=1`. It then forms `X_tau = Z + sigma_tau * E`; `sigma_tau` is the noise scale used by the score model. The 2D trainer reuses fixed validation noise and `tau` so its curve is comparable across epochs. The loss plot contains both training and validation loss by epoch. Diffusion generation separately uses a descending discrete sigma schedule for its Euler-Maruyama Langevin updates.

The 2D trainer is intentionally epoch-based: for each epoch it updates the model on every training batch, measures average training loss, then measures validation loss without updating the model. It returns the model and the two loss histories to `run.py`.

For a quick local run:

```bash
../special_energy/bin/python -m model.run --epochs 500 --max-samples 10000
```

Select flow matching with `--model flow`; the default is `--model diffusion`.
Training checkpoints are not saved by default. Add `--save-checkpoint` to either
runner to save the model weights, optimizer state, normalization values, run
settings, and loss histories as a small `.pt` file in `init_problem/predictions/`.
The checkpoint filename includes the run settings and timestamp.

### Fine-tuning trend sweeps

From `init_problem`, run three one-factor-at-a-time sweeps (frozen layers,
training sample count, then epochs) from the same 2D checkpoint:

```bash
python -m model.sweep \
  --data MD/train_data/path_to_finetuning_data.npz \
  --base-checkpoint predictions/path_to_base_checkpoint.pt
```

The defaults use 10 linearly spaced sample counts, epoch values
`25,50,...,250`, frozen-layer levels `0,1,2`, three repeats per setting,
control settings of 100,000 samples / 100 epochs / zero frozen layers, and a
fixed 10% held-out subset for Wasserstein-2 evaluation. The sample-count range
defaults to 10,000–100,000; override it with `--sample-min` and `--sample-max`
when needed to fit the available training archive. Each repeat starts from the
same checkpoint with a different seed. Sweep outputs are grouped by model and
timestamp under `predictions/finetuning/`, for example:

```text
predictions/finetuning/diffusion/20261126_140118/
  sweep_results.csv
  sweep_summary.csv
  sweep_trends.png
  sweep_status.json
  sweep_config.json
```

Only the trend figure is generated for the sweep; per-run plots, generated
sample archives, and prediction logs are skipped. Dataset arrays and the base
checkpoint are loaded once, then each run is trained and evaluated in-process.
Sweep trend and 2D map summary figures include a small model and dataset-name
label; the label uses the dataset filename without its directory or extension.
`md_time` and the Einstein, Kramers, and histogram-distance diagnostics are
skipped because sweeps do not plot or log them. Checkpoints are not saved unless
`--save-checkpoints` is passed; when enabled, the checkpoint paths are recorded
in the results CSV for later resampling. Standard sweeps flush results after
each run. Maps batch CSV flushes and status updates (10 runs or 10 minutes) and
generate the summary/figure once, avoiding per-run plot I/O. `sweep_status.json`
tracks the active run, elapsed time, and estimated time remaining. The
sweep prints its folder and status file path at startup. Flow-model sweeps use
the parallel `predictions/finetuning/flow/` folder.

Add `--save-checkpoints` to the sweep command when per-run checkpoints are
needed. Older sweep configurations predate this option; resuming one requires
`--save-checkpoints` to preserve its original checkpoint behavior.

Press Ctrl+C to stop the sweep. Completed runs remain saved; an interrupted run
is retried from its base checkpoint when resumed. Resume with the same sweep
arguments and the folder created by the original run:

```bash
python -m model.sweep \
  --data MD/train_data/path_to_finetuning_data.npz \
  --base-checkpoint predictions/path_to_base_checkpoint.pt \
  --resume-dir predictions/finetuning/diffusion/TIMESTAMP
```

Resume checks the saved configuration so settings cannot silently change.
For older sweep folders created before `sweep_config.json` was added, pass
`--adopt-legacy-results` only after confirming the original sweep arguments
match; those older runs cannot be checked against a saved manifest.

For a full factorial map across sample count, epochs, and frozen layers, add
`--mapping` to `model.sweep`. The default 2D output is one filled matrix per
frozen-layer level, with mean Wasserstein-2 values annotated in contrasting
text, plus one line plot per frozen-layer level showing distance against
training sample count (separate lines for each epoch count). Merging task
shards uses the same plots. Available best-run prediction PNGs are also
generated, along with training and validation loss curves for each selected
checkpoint. Use `--plot-type 3d` for one interactive 3D scatter instead.
With `--sample-scale log`, the training-sample axes in `sweep_trends.png` and
the per-frozen-layer sample curves use logarithmic scaling; matrix plots remain
unchanged.
Map plots use enlarged titles, labels, ticks, and legends; matrix sample-count
ticks are vertical to keep them distinct. The Wasserstein color scale matches
the matrix height, and its label matches the axis-label size. Training-sample
axis ticks are shown in thousands (for example, 10 means 10,000 samples), with
`(1e3)` in the axis label.
Configure the grid with `--sample-min`, `--sample-max`,
`--sample-points`, `--epoch-values`, and `--freeze-levels`. The defaults plan
900 runs; use `--dry-run` to inspect the plan.

On a local machine, `--workers N` runs N independent processes, then merges
their results and creates the plot once. Keep N within available RAM and GPU
capacity:

```bash
python -m model.sweep --mapping --workers 4 \
  --data MD/train_data/path_to_finetuning_data.npz \
  --base-checkpoint predictions/path_to_base_checkpoint.pt
```

On SLURM, use an array; each task gets a workload-balanced share of the run grid
and writes its own result shard. This example uses 100 tasks (about 9 runs per
task) and limits the cluster to 32 simultaneous jobs:

```bash
#SBATCH --array=0-99%32
#SBATCH --gres=gpu:1
#slurm: 1 gpu per task
cd init_problem
python -m model.sweep --mapping \
  --data MD/train_data/path_to_finetuning_data.npz \
  --base-checkpoint predictions/path_to_base_checkpoint.pt \
  --resume-dir /shared/scratch/my-map
```

Adjust the array range to the planned task count (or pass `--task-count` and
`--task-index` explicitly). After every task succeeds, merge and plot once:

```bash
python -m model.sweep --mapping --merge --resume-dir /shared/scratch/my-map
```

If some tasks did not finish, opt in to a partial merge. It plots only completed
and evaluated runs and leaves missing combinations blank/absent; the normal
merge remains strict. Rerun unfinished tasks with the same task indices and
`--resume-dir` (already recorded results are skipped), then rerun the merge to
refresh the figures:

```bash
python -m model.sweep --mapping --merge --allow-incomplete \
  --resume-dir /shared/scratch/my-map
```

For resume, rerun with the same worker/task count and output directory.

To draw fresh samples later from a sweep checkpoint, first run the sweep with
`--save-checkpoints`, then from `init_problem` run:

```bash
python -m model.predict \
  --checkpoint predictions/finetuning/diffusion/TIMESTAMP/checkpoints/path_to_run_checkpoint.pt \
  --plot results --resample --generated-samples 5000
```

Copy the full checkpoint path from the `checkpoint` column in the sweep results
CSV. Sweep runs do not pre-save generated samples; the first results plot samples
from the checkpoint and caches them beside it. Later plots reuse that cache unless
`--resample` is specified.

Resume training by passing the checkpoint to either runner:

```bash
python -m model.run --resume-checkpoint path/to/checkpoint.pt --epochs 100 --save-checkpoint
python -m init_problem.model.run_3D --resume-checkpoint path/to/checkpoint.pt --epochs 100 --save-checkpoint
```

The 3D prediction comparison uses a 3-by-3 layout. (0,0) shows generated samples
at an early physical MD time over the potential surface; (0,1) shows generated
samples at a late physical MD time. (0,2) shows all generated samples colored
by their physical-time conditions, without a legend.
The second row contains the reference/generated potential-energy distributions,
x-position histograms with the potential profile, and the learned
score/velocity field. The bottom row shows generated x and y positions versus
physical MD time separately, with the final panel showing the field at a
second time using the same vector scale as the first field panel.

Use `--early-time` and `--late-time` to select the fixed conditions in [0,0]
and [0,1] (defaults: first and last saved MD times). Conditional checkpoints
generate `--time-slice-samples` samples at each selected time. Joint checkpoints
select generated samples nearest the requested times. The x-time panel [2,0]
uses one marker color and no colorbar. The field in [1,2] is evaluated
at `--field-time` (default: the first saved MD time); [2,2] uses
`--field-time-secondary` (default: the middle saved time). Both field panels
show the generated initial position in their legend and share a vector scale
to make their time-dependent fields comparable. Plot only the first field panel,
without generating prediction samples, using `--plot field`:

```bash
python -m model.predict --checkpoint predictions/path_to_checkpoint.pt --plot field --field-time 100
```

The checkpoint supplies the original data path and model/training settings; `--epochs`
is the number of additional epochs. The resumed run writes a new checkpoint when
`--save-checkpoint` is given. If the saved data path is unavailable, pass `--data`.

Both networks are deliberately small MLPs. The diffusion implementation is a compact score-based baseline, not a full DDPM/SDE solver. Einstein diffusion and the Kramers rate remain MD-trajectory diagnostics; they are not predicted by either 2D model.

Each run compares held-out `(x, y)` validation positions with generated `(x, y)`
positions once after training. The final Wasserstein-2 score is recorded
in `prediction_log.csv` and appears in the default 2-by-2 results figure.
Select `--wasserstein-method exact|sinkhorn|sliced` to choose the calculation;
the default is `sliced`. Exact and Sinkhorn use dense pairwise costs and are
best for smaller sample sets.
