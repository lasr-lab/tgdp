# Temperature Guidance For Robust Reward Conditioning In Diffusion Planning

Johannes V. S. Busch and Roberto Calandra, Learning, Adaptive Systems, and Robotics (LASR) Lab, TU Dresden.
NeurIPS 2026.

[Paper (arXiv:2612.11086)](https://arxiv.org/abs/2612.11086)

This repository contains the code of temperature-guided diffusion planning (TGDP).

## Abstract

> Diffusion planners enable long-horizon planning through a generative process over full trajectories, mitigating
> compounding errors of autoregressive methods while handling multimodal futures. Reward conditioning via
> classifier-free guidance (CFG) yields high-performing plans but is brittle with respect to per-task hyperparameter
> choices, limiting its scalability. Our analysis reveals that guidance performance hinges on careful adaptation to the
> data manifold and reward distribution, contributing to CFG's hyperparameter fragility. We propose temperature-guided
> diffusion planning (TGDP), which adapts CFG to self-calibrate to these characteristics through temperature-conditioned
> sample reweighting during training and adaptive guidance at inference. TGDP mitigates the hyperparameter fragility of
> CFG and achieves competitive performance across standard benchmarks without per-task tuning, thus enabling more robust
> and practical diffusion-based planning.

---

## Method

### Diffusion planning

**Offline RL** learns a policy from a fixed dataset of trajectories.

**Diffusion planners** generate whole trajectories on three levels. In an episode (a), the agent replans at every
step. A plan (b) is a trajectory of future states, from which a policy $\pi$ obtains the next action. The plan is
sampled (c) by iterative denoising with the denoiser $\hat{D}_\theta$.

**Guidance** steers the denoising towards high-return plans. Classifier-free guidance (CFG) needs a target return
and a guide scale, both tuned for every dataset.

<p align="center">
  <img src="assets/diffusion-planner.svg" alt="Operational levels of a diffusion planner" width="500">
</p>

### Temperature-guided diffusion planning

TGDP conditions the denoiser on a temperature $\beta$ instead of a target return.

**Training** (left): every batch draws a temperature from $[-\beta_{\max}, \beta_{\max}]$ and weights its
samples by $\exp(\beta \cdot g_i)$ with their normalized return $g_i$. A positive temperature shifts the learned
distribution towards high returns.

**Inference** (right): every denoising step computes the targets for $-\beta_{\max}$, $0$ and $\beta_{\max}$.
The guide scale $s$ follows the collinearity of the guidance directions $d_+$ and $d_-$: large within one mode of
the data, small across modes.

<p align="center">
  <img src="assets/tgdp-overview.svg" alt="Overview of TGDP training and inference" width="450">
</p>

---

## Results

### Comparison of the guidance methods

Normalized returns of the guidance methods on D4RL locomotion as reported in the paper: mean ± standard error over
five trainings × 300 evaluation episodes. CG, CFG and CFG+MCSS are tuned per dataset; MCSS, TGDP and TGDP-V use one
setting for all datasets.

| Environment     | Dataset       | CG          | MCSS        | CFG         | CFG+MCSS    | TGDP        | TGDP-V      |
|-----------------|---------------|-------------|-------------|-------------|-------------|-------------|-------------|
| **HalfCheetah** | Medium-Expert | 93.6 ± 0.1  | 90.7 ± 0.1  | 94.1 ± 0.1  | 93.9 ± 0.1  | 92.8 ± 0.1  | 92.9 ± 0.1  |
|                 | Medium-Replay | 35.9 ± 0.2  | 41.0 ± 0.0  | 43.7 ± 0.1  | 43.5 ± 0.1  | 43.0 ± 0.1  | 43.0 ± 0.1  |
|                 | Medium        | 44.6 ± 0.0  | 42.7 ± 0.1  | 48.8 ± 0.0  | 46.7 ± 0.1  | 45.2 ± 0.0  | 45.2 ± 0.0  |
| **Hopper**      | Medium-Expert | 110.5 ± 0.1 | 108.3 ± 0.3 | 111.4 ± 0.1 | 111.5 ± 0.1 | 110.6 ± 0.1 | 110.3 ± 0.1 |
|                 | Medium-Replay | 54.1 ± 0.7  | 90.9 ± 0.3  | 95.0 ± 0.2  | 96.0 ± 0.0  | 96.1 ± 0.0  | 93.4 ± 0.2  |
|                 | Medium        | 94.4 ± 0.2  | 67.4 ± 0.4  | 97.5 ± 0.2  | 93.0 ± 0.3  | 98.0 ± 0.1  | 97.4 ± 0.0  |
| **Walker2D**    | Medium-Expert | 107.8 ± 0.1 | 107.7 ± 0.1 | 108.8 ± 0.1 | 109.7 ± 0.0 | 108.5 ± 0.0 | 108.7 ± 0.0 |
|                 | Medium-Replay | 53.3 ± 0.7  | 70.1 ± 0.5  | 74.6 ± 0.5  | 75.4 ± 0.5  | 79.0 ± 0.4  | 81.7 ± 0.3  |
|                 | Medium        | 77.2 ± 0.4  | 77.1 ± 0.3  | 79.2 ± 0.3  | 81.2 ± 0.2  | 78.3 ± 0.3  | 79.1 ± 0.3  |
| **Average**     |               | 74.6        | 77.3        | 83.7        | 83.4        | 83.5        | 83.5        |

### Robustness to the sampling hyperparameters

Return of CFG (left) and TGDP (right) over their sampling hyperparameters on the individual locomotion datasets and
aggregated over them, normalized to the maximum of each dataset. The best setting of CFG differs between datasets,
which prevents a single default. TGDP has a broad region of settings that is close to the maximum on all datasets.

<p align="center">
  <img src="assets/hp-grid-cfg-vs-tgdp-locomotion.svg" alt="Return of CFG and TGDP over their sampling hyperparameters" width="730">
</p>

### Tuning effort

The best return found so far over the trials of a hyperparameter search of the sampling parameters, in percent of the
best return the searches of the method found. The numbers mark the trial at which a method reaches 98.5 % on average
over the nine datasets.

<p align="center">
  <img src="assets/hpo-burden-locomotion.svg" alt="Best return over the number of hyperparameter search trials" width="750">
</p>

---

## Installation

Requirements: Linux, Python 3.12 or newer (installed by the conda environment) and a CUDA-capable GPU.

### Setup MuJoCo for D4RL environments

The D4RL locomotion environments need MuJoCo 2.1.

```bash
# Create MuJoCo dir.
MUJOCO_DIR=~/.mujoco
mkdir -p $MUJOCO_DIR

# Download and unpack MuJoCo 2.1.0.
wget https://github.com/deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz -O $MUJOCO_DIR/mujoco210.tar.gz
tar -xzf $MUJOCO_DIR/mujoco210.tar.gz -C $MUJOCO_DIR
rm $MUJOCO_DIR/mujoco210.tar.gz
```

### Install dependencies

```bash
# Clone the repository
git clone https://github.com/lasr-lab/tgdp.git
cd tgdp

# Create the conda environment from the environment.yml.
conda env create -f environment.yml

# Activate the conda environment.
conda activate tgdp

# Set environment variables.
conda env config vars set LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:${HOME}/.mujoco/mujoco210/bin:/usr/lib/nvidia
conda env config vars set MUJOCO_PY_MUJOCO_PATH=${HOME}/.mujoco/mujoco210

# Reactivate the conda environment, so that the variables are set.
conda activate tgdp

# Install uv, which resolves the dependencies declared in pyproject.toml.
pip install uv

# Install tgdp and its dependencies.
uv pip install -e .
```

Rollout videos are rendered offscreen. On a machine without a display, set `MUJOCO_GL=egl`.

---

## Running Models

Run the scripts from the repository root:

```bash
python scripts/<script>.py --mode <train|test|optim> --env <environment>-<dataset>-v2
```

- `<script>` is one of the scripts in the table below; its configs are in `config/<script>/` (see
  [Configuration](#configuration)).
- `<environment>` is `halfcheetah`, `hopper` or `walker2d`, and `<dataset>` is `medium`, `medium-replay` or
  `medium-expert`, for example `hopper-medium-v2`.
- `train` trains the model and saves checkpoints to the run folder.
- `test` loads the checkpoint of the run, rolls out `trainer.n_test_episodes` episodes (default 32), logs the
  normalized return and saves a video of the first episode to `<run folder>/render/rollout.mp4`.
- `optim` searches the sampling hyperparameters of the method on a trained run with Optuna.

| Method            | `<script>`                                                    | Description |
|-------------------|---------------------------------------------------------------|-------------|
| TGDP              | `experiments/offline_rl/temperature_guided_diffusion`         | Temperature-guided diffusion planning, our method. |
| TGDP-V            | `experiments/offline_rl/temperature_guided_diffusion_veteran` | TGDP with the planning stride and diffusion action policy of Diffusion Veteran. |
| CFG               | `experiments/offline_rl/classifier_free_guidance`             | Classifier-free guidance on a target return. |
| CG                | `experiments/offline_rl/classifier_guidance`                  | Classifier guidance with a return predictor. |
| MCSS              | `experiments/offline_rl/monte_carlo_selection`                | Samples several plans and executes the one with the highest predicted return. |
| CFG+MCSS          | `experiments/offline_rl/classifier_free_guidance_mcss`        | CFG combined with MCSS. |
| Diffuser          | `baselines/janner_diffuser`                                   | Reimplementation of [Janner et al., 2022](https://arxiv.org/abs/2205.09991). |
| Decision Diffuser | `baselines/ajay_dd`                                           | Reimplementation of [Ajay et al., 2023](https://arxiv.org/abs/2211.15657). |
| Diffusion Veteran | `baselines/lu_dv`                                             | Reimplementation of [Lu et al., 2025](https://arxiv.org/abs/2503.00535). |

### Configuration

The configs are [Hydra](https://hydra.cc) YAML files in the config directory of the method:

```
config/<script>/defaults.yaml                                                   # Settings of the method.
config/<script>/environments/locomotion/locomotion.yaml                         # Settings for D4RL locomotion.
config/<script>/environments/locomotion/datasets/<environment>-<dataset>.yaml   # Settings of one dataset, if any.
```

Any config key can be overridden on the command line after the script arguments:

```bash
python scripts/experiments/offline_rl/temperature_guided_diffusion.py --mode test --env hopper-medium-v2 \
    seed=0 results_dir=/path/to/results diffusion_guidance.guide_scale=20 diffusion_guidance.guide_scale_alpha=4
```

- `results_dir` is the folder that holds the run folders (default `~/results`). A run folder is named
  `<method>_<env>`, for example `tgdp_hopper-medium-v2`, and contains the config, the checkpoints, the logs and the
  rendered video.
- `seed` seeds the Python, NumPy and PyTorch generators and the rollout environments. It is unset by default.

### Evaluating runs over a grid of settings

`scripts/evaluate_runs.py` evaluates trained run folders over a grid of config overrides and appends every episode
return to a CSV file. It resumes where it stopped when the same command is run again.

```bash
python scripts/evaluate_runs.py ~/results/tgdp_hopper-* --output "{run}/eval_grid.csv" \
    --sweep diffusion_guidance.guide_scale=0:40:8 --sweep diffusion_guidance.guide_scale_alpha=0:5:1
```

See the docstring of the script for all options.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{busch2026temperature,
  title         = {Temperature Guidance For Robust Reward Conditioning In Diffusion Planning},
  author        = {Busch, Johannes V. S. and Calandra, Roberto},
  booktitle     = {Advances in Neural Information Processing Systems},
  year          = {2026},
  eprint        = {2612.11086},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Contact

For questions or feedback, please open an issue on GitHub or contact [jbusch@lasr.org](mailto:jbusch@lasr.org).
