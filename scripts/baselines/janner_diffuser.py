"""Reimplementation of Janner et al. diffuser baseline."""

from omegaconf import DictConfig

from scripts.experiment_runner import OptimSpec, RunnerSpec, Trial, run_cli


def _enqueue_janner_diffuser_params(cfg: DictConfig) -> dict[str, float | int]:
    """Return the sampling parameters of the config as the first trial.

    Args:
        cfg (DictConfig): The configuration of the run.

    Returns:
        dict[str, float | int]: The guide scale and the number of final steps without guidance.

    """
    return {
        "guide_scale": cfg.diffusion_guidance.guide_scales.mc_return,
        "guide_sample_until_step": cfg.diffusion_guidance.guide_sample_until_step,
    }


def _apply_janner_diffuser_optim(trial: Trial, cfg_cp: DictConfig) -> None:
    """Apply Janner diffuser baseline sampling-parameter suggestions to a config copy.

    Args:
        trial (Trial): Optuna trial proposing parameters.
        cfg_cp (DictConfig): Mutable configuration copy for this trial.

    """
    cfg_cp.diffusion_guidance.guide_scales.mc_return = trial.suggest_float("guide_scale", 0.0002, 1.0, log=True)
    cfg_cp.diffusion_guidance.guide_sample_until_step = trial.suggest_int("guide_sample_until_step", 0, 10)


JANNER_DIFFUSER_OPTIM = OptimSpec(
    enqueue_params=_enqueue_janner_diffuser_params,
    suggest_and_apply=_apply_janner_diffuser_optim,
)

if __name__ == "__main__":
    run_cli(
        RunnerSpec(
            config_dir="config/baselines/janner_diffuser",
            modes=("train", "test", "optim"),
            description="Run Janner et al. diffuser baseline experiments (train, test, optim).",
            optim=JANNER_DIFFUSER_OPTIM,
        )
    )
