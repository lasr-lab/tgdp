"""Monte-Carlo Sampling with Selection experiment script."""

from omegaconf import DictConfig

from scripts.experiment_runner import OptimSpec, RunnerSpec, Trial, run_cli


def _apply_monte_carlo_selection_optim(trial: Trial, cfg_cp: DictConfig) -> None:
    """Apply Monte Carlo selection sampling-parameter suggestions to a config copy.

    Args:
        trial (Trial): Optuna trial proposing parameters.
        cfg_cp (DictConfig): Mutable configuration copy for this trial.

    """
    cfg_cp.planner.ensemble_num_samples = trial.suggest_int("ensemble_num_samples", 1, 50)


MONTE_CARLO_SELECTION_OPTIM = OptimSpec(
    enqueue_params=lambda cfg: {"ensemble_num_samples": cfg.planner.ensemble_num_samples},
    suggest_and_apply=_apply_monte_carlo_selection_optim,
)

if __name__ == "__main__":
    run_cli(
        RunnerSpec(
            config_dir="config/experiments/offline_rl/monte_carlo_selection",
            modes=("train", "test", "optim"),
            description="Run Monte Carlo selection experiments for offline RL (train, test, optim).",
            optim=MONTE_CARLO_SELECTION_OPTIM,
        )
    )
