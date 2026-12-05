"""Reimplementation of Ajay et al. decision diffusion baseline."""

from omegaconf import DictConfig

from scripts.experiment_runner import OptimSpec, RunnerSpec, Trial, run_cli


def _apply_ajay_dd_optim(trial: Trial, cfg_cp: DictConfig) -> None:
    """Apply Ajay DD baseline sampling-parameter suggestions to a config copy.

    Args:
        trial (Trial): Optuna trial proposing parameters.
        cfg_cp (DictConfig): Mutable configuration copy for this trial.

    """
    cfg_cp.diffusion_guidance.guide_scale = trial.suggest_float("guide_scale", 0.5, 6.0)
    cfg_cp.guides.mc_return.cfg_target_value = trial.suggest_float("target_value", 0.5, 1.2)


AJAY_DD_OPTIM = OptimSpec(
    enqueue_params=lambda cfg: {
        "target_value": cfg.guides.mc_return.cfg_target_value,
        "guide_scale": cfg.diffusion_guidance.guide_scale,
    },
    suggest_and_apply=_apply_ajay_dd_optim,
)

if __name__ == "__main__":
    run_cli(
        RunnerSpec(
            config_dir="config/baselines/ajay_dd",
            modes=("train", "test", "optim"),
            description="Run Ajay et al. decision diffusion baseline experiments (train, test, optim).",
            optim=AJAY_DD_OPTIM,
        )
    )
