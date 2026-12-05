"""Reimplementation of Lu et al. diffusion planner baseline."""

from omegaconf import DictConfig

from scripts.experiment_runner import OptimSpec, RunnerSpec, Trial, run_cli


def _apply_lu_dv_optim(trial: Trial, cfg_cp: DictConfig) -> None:
    """Apply Lu DV baseline sampling-parameter suggestions to a config copy.

    Args:
        trial (Trial): Optuna trial proposing parameters.
        cfg_cp (DictConfig): Mutable configuration copy for this trial.

    """
    cfg_cp.planner.ensemble_num_samples = trial.suggest_int("ensemble_num_samples", 5, 100)


LU_DV_OPTIM = OptimSpec(
    enqueue_params=lambda cfg: {"ensemble_num_samples": cfg.planner.ensemble_num_samples},
    suggest_and_apply=_apply_lu_dv_optim,
)

if __name__ == "__main__":
    run_cli(
        RunnerSpec(
            config_dir="config/baselines/lu_dv",
            modes=("train", "test", "optim"),
            description="Run Lu et al. diffusion planner baseline experiments (train, test, optim).",
            optim=LU_DV_OPTIM,
        )
    )
