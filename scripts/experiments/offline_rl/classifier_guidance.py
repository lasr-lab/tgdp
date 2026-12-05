"""Classifier Guidance experiment script."""

from omegaconf import DictConfig

from scripts.experiment_runner import OptimSpec, RunnerSpec, Trial, run_cli


def _apply_classifier_guidance_optim(trial: Trial, cfg_cp: DictConfig) -> None:
    """Apply classifier-guidance sampling-parameter suggestions to a config copy.

    Args:
        trial (Trial): Optuna trial proposing parameters.
        cfg_cp (DictConfig): Mutable configuration copy for this trial.

    """
    cfg_cp.diffusion_guidance.guide_scales.mc_return = trial.suggest_float("guide_scale", 0.0002, 1.0, log=True)
    cfg_cp.diffusion_guidance.guide_sample_until_step = trial.suggest_int("guide_sample_until_step", 0, 10)


CLASSIFIER_GUIDANCE_OPTIM = OptimSpec(
    enqueue_params=lambda cfg: {
        "guide_scale": cfg.diffusion_guidance.guide_scales.mc_return,
        "guide_sample_until_step": cfg.diffusion_guidance.guide_sample_until_step,
    },
    suggest_and_apply=_apply_classifier_guidance_optim,
)

if __name__ == "__main__":
    run_cli(
        RunnerSpec(
            config_dir="config/experiments/offline_rl/classifier_guidance",
            modes=("train", "test", "optim"),
            description="Run classifier guidance experiments for offline RL (train, test, optim).",
            optim=CLASSIFIER_GUIDANCE_OPTIM,
        )
    )
