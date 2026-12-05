"""Classifier-Free Guidance experiment script."""

from omegaconf import DictConfig

from scripts.experiment_runner import OptimSpec, RunnerSpec, Trial, run_cli


def _apply_classifier_free_guidance_optim(trial: Trial, cfg_cp: DictConfig) -> None:
    """Apply classifier-free guidance sampling-parameter suggestions to a config copy.

    Args:
        trial (Trial): Optuna trial proposing parameters.
        cfg_cp (DictConfig): Mutable configuration copy for this trial.

    """
    cfg_cp.diffusion_guidance.guide_scale = trial.suggest_float("guide_scale", 0.5, 7.0)
    cfg_cp.guides.mc_return.cfg_target_value = trial.suggest_float("target_value", 0.5, 1.2)


CLASSIFIER_FREE_GUIDANCE_OPTIM = OptimSpec(
    enqueue_params=lambda cfg: {
        "target_value": cfg.guides.mc_return.cfg_target_value,
        "guide_scale": cfg.diffusion_guidance.guide_scale,
    },
    suggest_and_apply=_apply_classifier_free_guidance_optim,
)

if __name__ == "__main__":
    run_cli(
        RunnerSpec(
            config_dir="config/experiments/offline_rl/classifier_free_guidance",
            modes=("train", "test", "optim"),
            description="Run classifier-free guidance experiments for offline RL (train, test, optim).",
            optim=CLASSIFIER_FREE_GUIDANCE_OPTIM,
        )
    )
