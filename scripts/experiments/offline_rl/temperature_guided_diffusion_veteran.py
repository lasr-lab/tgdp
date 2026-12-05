"""Temperature Guided Diffusion Veteran experiment script."""

from omegaconf import DictConfig

from scripts.experiment_runner import OptimSpec, RunnerSpec, Trial, run_cli


def _apply_tgdp_optim(trial: Trial, cfg_cp: DictConfig) -> None:
    """Apply TGDP sampling-parameter suggestions to a config copy.

    Args:
        trial (Trial): Optuna trial proposing parameters.
        cfg_cp (DictConfig): Mutable configuration copy for this trial.

    """
    cfg_cp.diffusion_guidance.guide_scale = trial.suggest_float("guide_scale", 0.0, 40.0)
    cfg_cp.diffusion_guidance.guide_scale_alpha = trial.suggest_float("guide_scale_alpha", 0.0, 10.0)


TGDP_OPTIM = OptimSpec(
    enqueue_params=lambda cfg: {
        "guide_scale": cfg.diffusion_guidance.guide_scale,
        "guide_scale_alpha": cfg.diffusion_guidance.guide_scale_alpha,
    },
    suggest_and_apply=_apply_tgdp_optim,
)

if __name__ == "__main__":
    run_cli(
        RunnerSpec(
            config_dir="config/experiments/offline_rl/temperature_guided_diffusion_veteran",
            modes=("train", "test", "optim"),
            description="Run temperature-guided diffusion veteran experiments for offline RL (train, test, optim).",
            optim=TGDP_OPTIM,
        )
    )
