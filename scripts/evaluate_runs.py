"""Evaluate trained runs over a grid of config overrides and append the episode returns to a CSV file.

Each run folder (a training run's results folder with config.yaml and checkpoints/) is loaded with its saved config.
Every grid cell is tested --repeats times with 100 episodes each, and every episode return is written as one CSV row.

Options:
    runs                   Run folders to evaluate.
    --output CSV           File the returns are appended to; "{run}" stands for the run folder, so that every run has
                           its own file.
    --sweep KEY=VALUES     Swept config key with values "start:stop:step" (stop included) or "a,b,c". Several sweeps
                           form a grid of all combinations.
    --combo KEY=VALUE,...  One grid cell setting several keys; repeat for more cells. Replaces --sweep.
    --set KEY=VALUE        Fixed override, not written to the CSV.
    --from-repo-config KEY Take this key from the current repo config instead of the saved run config.
    --repeats N            Tests per run and grid cell (default 3).
    --list                 Print the progress per run and exit.
    --collect CSV          Write the rows of all runs and grid cells of the command to this CSV, replacing it, and exit.

If the run config sets seed (or --set seed=N is given), test i of a run and grid cell is seeded with a seed derived
from (seed, i) by derive_test_seed, so every test is reproducible, all grid cells of a run see the same seeds, and
runs with different seeds never share a test seed.

Tests already in the output are skipped, so a stopped or crashed evaluation continues when the same command is run
again, and raising --repeats or adding sweep values extends it. If a test fails all its attempts, the later tests of
its run and grid cell are left to the next start, so the rows of a cell are always its tests 0, 1, ... in order, and
the script exits with an error once the other cells are done. A test is written in one piece once it is finished; a
test cut off while being written is removed on the next start. Only one process may write to an output file at a
time.

Examples:
    python scripts/evaluate_runs.py ~/results/tgdp_hopper-* --output "{run}/eval_grid.csv" \
        --sweep diffusion_guidance.guide_scale=0:40:8 --sweep diffusion_guidance.guide_scale_alpha=0:5:1
    python scripts/evaluate_runs.py ~/results/tgdp_hopper-* --output "{run}/eval_grid.csv" \
        --sweep diffusion_guidance.guide_scale=0:40:8 --sweep diffusion_guidance.guide_scale_alpha=0:5:1 \
        --collect grid_tgdp_hopper.csv
    python scripts/evaluate_runs.py ~/results/cfg_hopper-* --output table.csv \
        --from-repo-config guides.mc_return.cfg_target_value

"""

from __future__ import annotations

import argparse
import copy
import inspect
import io
import logging
import os
import re
import sys
import traceback
from collections import defaultdict
from itertools import product
from time import sleep
from typing import Any

import lightning  # noqa: F401, prevents double logging
import numpy as np
import pandas as pd
import torch
import yaml
from hydra.utils import get_object
from omegaconf import DictConfig, OmegaConf

from tgdp.utils.configs import compare_configs, instantiate_config, load_config, register_resolvers
from tgdp.utils.setup import set_seed, suppress_external_logging

# Set up logging.
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
    handlers=[logging.StreamHandler()],
)

# Register custom resolvers for OmegaConf.
register_resolvers()

# Set up torch to be fast.
torch.set_float32_matmul_precision("medium")
torch.set_default_dtype(torch.float32)
torch.backends.cudnn.benchmark = True

# Episodes per test. Done tests are counted as rows / EPISODES_PER_TEST, so changing it needs a new output file.
EPISODES_PER_TEST = 100

# Failed tests are retried this often before the cell is skipped; a rerun of the command retries skipped cells.
MAX_RETRIES = 3

ALGO_CONFIG_DIRS = {
    "ajay": "config/baselines/ajay_dd",
    "janner": "config/baselines/janner_diffuser",
    "lu": "config/baselines/lu_dv",
    "cg": "config/experiments/offline_rl/classifier_guidance",
    "cfg": "config/experiments/offline_rl/classifier_free_guidance",
    "mcss": "config/experiments/offline_rl/monte_carlo_selection",
    "cfgmcss": "config/experiments/offline_rl/classifier_free_guidance_mcss",
    "tgdp": "config/experiments/offline_rl/temperature_guided_diffusion",
    "tgdpv": "config/experiments/offline_rl/temperature_guided_diffusion_veteran",
}

# Identifies a run in the CSV: (algo, env, postfix, version).
RunKey = tuple[str, str, str, str]


def parse_value(text: str) -> Any:
    """Parse a command line value as YAML scalar, e.g. "4" -> 4, "0.5" -> 0.5, "true" -> True.

    Args:
        text (str): The value as given on the command line.

    Returns:
        Any: The parsed value.

    """
    value = yaml.safe_load(text)
    if isinstance(value, str):
        # YAML 1.1 reads exponent notation without a dot, e.g. "1e-3", as a string.
        try:
            return float(value)
        except ValueError:
            pass
    return value


def parse_assignment(text: str) -> tuple[str, str]:
    """Split "key=value" into key and value.

    Args:
        text (str): The assignment.

    Returns:
        tuple[str, str]: The dotted config key and the unparsed value.

    """
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"Expected key=value, got '{text}'.")
    return key, value


def parse_sweep_values(spec: str) -> list[Any]:
    """Parse the values of a sweep: "start:stop:step" (stop included) or a comma separated list.

    Args:
        spec (str): The value specification, e.g. "0:40:4" or "1,2,3".

    Returns:
        list[Any]: The sweep values. Ranges of integers give ints, other ranges floats rounded to 6 decimals.

    """
    parts = spec.split(":")
    if len(parts) == 1:
        return [parse_value(v) for v in spec.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"Expected start:stop:step, got '{spec}'.")
    start, stop, step = (float(p) for p in parts)
    if step <= 0 or stop < start:
        raise argparse.ArgumentTypeError(f"Expected start <= stop and step > 0, got '{spec}'.")
    n = int(np.floor((stop - start) / step + 1e-9)) + 1
    values = [round(start + i * step, 6) for i in range(n)]
    if all(float(p).is_integer() for p in (start, step)):
        return [int(v) for v in values]
    return values


def build_grid(sweeps: list[str], combos: list[str]) -> tuple[list[str], list[dict[str, Any]]]:
    """Build the grid cells from --sweep or --combo arguments.

    Args:
        sweeps (list[str]): Sweeps "key=values"; the grid is their Cartesian product.
        combos (list[str]): Explicit cells "key=value,key=value"; all must set the same keys.

    Returns:
        tuple[list[str], list[dict[str, Any]]]: The swept keys and one override dict per grid cell.

    """
    if sweeps and combos:
        raise SystemExit("Use either --sweep or --combo, not both.")
    if combos:
        cells = [dict((k, parse_value(v)) for k, v in map(parse_assignment, combo.split(","))) for combo in combos]
        keys = list(cells[0])
        if any(set(cell) != set(keys) for cell in cells):
            raise SystemExit("All --combo settings must set the same keys.")
        return keys, [{k: cell[k] for k in keys} for cell in cells]
    parsed = [parse_assignment(s) for s in sweeps]
    keys = [k for k, _ in parsed]
    if len(set(keys)) != len(keys):
        raise SystemExit("Each key may only be swept once.")
    values = [parse_sweep_values(v) for _, v in parsed]
    return keys, [dict(zip(keys, cell)) for cell in product(*values)]


def parse_run_folder_name(run: str) -> RunKey:
    """Parse a run folder name "<algo>_<env>[_<postfix>][_<version>]" into (algo, env, postfix, version).

    The algorithm contains no underscore and the environment ends with its version "-v<number>", so the postfix may
    itself contain underscores; a trailing number is the version of the run.

    Args:
        run (str): The run folder name.

    Returns:
        RunKey: The algorithm, environment, postfix ("" if none) and version ("0" if none).

    """
    match = re.fullmatch(r"([^_]+)_(.+?-v\d+)((?:_.+)?)", run)
    if match is None:
        raise SystemExit(f"Cannot parse run folder name '{run}'.")
    algo, env, rest_str = match.groups()
    rest = rest_str.split("_")[1:]
    version = rest.pop() if rest and rest[-1].isdigit() else "0"
    return algo, env, "_".join(rest), version


def set_dotted(config: DictConfig, key: str, value: Any) -> None:
    """Set an existing dotted key, e.g. "diffusion_guidance.guide_scale", in the config.

    Args:
        config (DictConfig): The config to modify in place.
        key (str): The dotted key; all parent keys must exist, and the last key must exist or be a parameter of the
            parent's _target_ (any key if the _target_ takes **kwargs).
        value (Any): The new value.

    """
    *parents, leaf = key.split(".")
    node = config
    for k in parents:
        if not isinstance(node, DictConfig) or k not in node:
            raise SystemExit(f"Config has no key '{key}'.")
        node = node[k]
    if not isinstance(node, DictConfig):
        raise SystemExit(f"Config has no key '{key}'.")
    if leaf not in node:
        parameters = inspect.signature(get_object(node._target_)).parameters if "_target_" in node else {}
        takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
        if leaf not in parameters and not takes_kwargs:
            raise SystemExit(f"Config has no key '{key}'.")
    node[leaf] = value


def log_config_diffs(old_config: DictConfig, new_config: DictConfig, run_folder: str, source: str) -> None:
    """Log the config values that differ from the saved run config.

    Args:
        old_config (DictConfig): The config before the change.
        new_config (DictConfig): The config after the change.
        run_folder (str): The run folder, for the log message.
        source (str): What caused the change, for the log message.

    """
    differences = compare_configs(new_config, old_config)
    if not differences:
        return
    logger.warning("Testing %s changes for %s:", source, run_folder)
    for key, new_value, old_value in differences:
        logger.warning("%s: %s -> %s", key, old_value, new_value)


def load_run_config(run_folder: str, set_overrides: dict[str, Any], from_repo_config: list[str]) -> DictConfig:
    """Load the saved config of a run and apply the fixed overrides.

    Args:
        run_folder (str): The run folder containing config.yaml and checkpoints/.
        set_overrides (dict[str, Any]): Fixed values for dotted keys.
        from_repo_config (list[str]): Dotted keys whose values are taken from the current repo config of the run's
            algorithm and environment.

    Returns:
        DictConfig: The config to test, loading the checkpoint from run_folder.

    """
    saved = OmegaConf.load(os.path.join(run_folder, "config.yaml"))
    assert isinstance(saved, DictConfig)
    config = copy.deepcopy(saved)
    # The run folder may have been moved since training.
    config.results_dir = os.path.dirname(run_folder)
    config.experiment_name = os.path.basename(run_folder)
    config.trainer.load_ckpt = True
    if from_repo_config:
        algo = parse_run_folder_name(os.path.basename(run_folder))[0]
        if algo not in ALGO_CONFIG_DIRS:
            raise SystemExit(f"Unknown algorithm '{algo}' of {run_folder}; known: {sorted(ALGO_CONFIG_DIRS)}.")
        repo_config = load_config(str(config.env), ALGO_CONFIG_DIRS[algo], [])
        missing = object()
        for key in from_repo_config:
            value = OmegaConf.select(repo_config, key, default=missing, throw_on_missing=True)
            if value is missing:
                raise SystemExit(f"Repo config has no key '{key}'.")
            OmegaConf.update(config, key, value, merge=False)
    for key, value in set_overrides.items():
        set_dotted(config, key, value)
    log_config_diffs(saved, config, run_folder, "fixed override")
    return config


def test(cfg: DictConfig, n_episodes: int) -> list[float]:
    """Roll out the trained model of a config.

    Args:
        cfg (DictConfig): The run config with checkpoint loading enabled. If it sets seed, the test is seeded with it.
        n_episodes (int): The number of episodes to roll out.

    Returns:
        list[float]: Per-episode returns, normalized (x100) if the environment supports it.

    """
    suppress_external_logging(suppress=cfg.get("suppress_external_logging", False))
    if cfg.get("seed") is not None:
        set_seed(int(cfg.seed))
    trainer, dataset, renderer = instantiate_config(cfg)
    norm_env = None
    try:
        episodes = trainer.rollout_episodes(n_episodes)
        returns = np.array([np.sum(ep["rewards"]) for ep in episodes])
        norm_env = dataset.make_env()
        if hasattr(norm_env, "get_normalized_score"):
            returns = 100 * norm_env.get_normalized_score(returns)  # type: ignore[attr-defined]
        logger.info(f"Return mean: {np.mean(returns)}, ste: {np.std(returns) / np.sqrt(len(returns))}")
        return [float(r) for r in returns]
    finally:
        if norm_env is not None:
            norm_env.close()
        renderer.close()
        del renderer, dataset, trainer


def derive_test_seed(seed: int, test_idx: int) -> int:
    """Return the seed of a test, derived from the run seed and the test index.

    Different (seed, test_idx) pairs give unrelated seeds, so the tests of runs with different seeds draw different
    episodes.

    Args:
        seed (int): The seed of the run config, at least 0.
        test_idx (int): Index of the test within the run and grid cell.

    Returns:
        int: The seed of the test, in [0, 2**32).

    """
    return int(np.random.SeedSequence([seed, test_idx]).generate_state(1)[0])


def test_with_retries(
    config: DictConfig, cell: dict[str, Any], run_folder: str, n_episodes: int, test_idx: int
) -> list[float]:
    """Test one grid cell of a run, retrying on failure.

    Args:
        config (DictConfig): The run config with the fixed overrides applied.
        cell (dict[str, Any]): The grid cell overrides.
        run_folder (str): The run folder, for log messages.
        n_episodes (int): The number of episodes to roll out.
        test_idx (int): Index of the test within the run and grid cell. If the config sets seed, the test and its
            retries are seeded with derive_test_seed(seed, test_idx).

    Returns:
        list[float]: The episode returns, or an empty list if all attempts failed.

    """
    cell_config = copy.deepcopy(config)
    for key, value in cell.items():
        set_dotted(cell_config, key, value)
    if cell_config.get("seed") is not None:
        cell_config.seed = derive_test_seed(int(cell_config.seed), test_idx)
    for attempt in range(MAX_RETRIES + 1):
        try:
            logger.info(f"Testing {run_folder} with {cell}")
            return test(cell_config, n_episodes)
        except Exception:
            traceback.print_exception(*sys.exc_info(), file=sys.stderr)
            logger.warning(f"Test of {run_folder} with {cell} failed (attempt {attempt + 1}/{MAX_RETRIES + 1}).")
            if attempt < MAX_RETRIES:
                sleep(5)
    logger.error(f"Skipping {run_folder} with {cell}.")
    return []


def read_output(output: str, header: list[str], n_episodes: int) -> pd.DataFrame:
    """Read an output CSV as strings, without a test that was cut off while being written.

    Args:
        output (str): The CSV file; it need not exist.
        header (list[str]): The expected columns; an existing file must have exactly these.
        n_episodes (int): The number of episodes per test.

    Returns:
        pd.DataFrame: The rows, empty if the file does not exist.

    """
    if not os.path.exists(output) or os.path.getsize(output) == 0:
        return pd.DataFrame(columns=header)
    with open(output) as f:
        lines = without_cut_off_test(f.readlines(), n_episodes)
    df = pd.read_csv(io.StringIO("".join(lines)), dtype=str, keep_default_na=False)
    if list(df.columns) != header:
        raise SystemExit(f"{output} has the columns {list(df.columns)}, expected {header}. Use another --output.")
    return df


def count_done_rows(df: pd.DataFrame) -> dict[tuple[str, ...], int]:
    """Count the rows per run and grid cell.

    Args:
        df (pd.DataFrame): The rows of an output CSV.

    Returns:
        dict[tuple[str, ...], int]: Row counts keyed by the string values of all columns except "value".

    """
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    for row in df[list(df.columns[:-1])].itertuples(index=False):
        counts[tuple(row)] += 1
    return counts


def without_cut_off_test(lines: list[str], n_episodes: int) -> list[str]:
    """Return the lines of an output CSV without a test that was cut off while being written.

    A cut off test can only be the last one in the file.

    Args:
        lines (list[str]): The lines of the CSV, including the header.
        n_episodes (int): The number of episodes per test.

    Returns:
        list[str]: The lines without the rows of a cut off test.

    """
    lines = list(lines)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
    # The rows of one test are contiguous, so the rows of a cut off test are the last rows of their cell.
    if len(lines) > 1:
        cell = lines[-1].rsplit(",", 1)[0]
        n_rows = sum(1 for line in lines[1:] if line.rsplit(",", 1)[0] == cell)
        n_partial = n_rows % n_episodes
        if n_partial and all(line.rsplit(",", 1)[0] == cell for line in lines[-n_partial:]):
            del lines[-n_partial:]
    return lines


def remove_cut_off_test(output: str, n_episodes: int) -> None:
    """Remove a test that was cut off while being written from an output CSV.

    Args:
        output (str): The CSV file; it need not exist.
        n_episodes (int): The number of episodes per test.

    """
    if not os.path.exists(output):
        return
    with open(output) as f:
        all_lines = f.readlines()
    n_lines = len(all_lines)
    lines = without_cut_off_test(all_lines, n_episodes)
    if len(lines) < n_lines:
        logger.warning(f"Removing {n_lines - len(lines)} rows of a cut off test from {output}.")
        tmp = output + ".tmp"
        with open(tmp, "w") as f:
            f.writelines(lines)
        os.replace(tmp, output)


def main() -> None:
    """Evaluate the given runs over the grid and append the returns to the output CSV."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="Run folders, e.g. ~/results/tgdp_hopper-medium-v2_1.")
    parser.add_argument(
        "--output", required=True, help='CSV file the returns are appended to; "{run}" stands for the run folder.'
    )
    parser.add_argument(
        "--sweep",
        action="append",
        default=[],
        metavar="KEY=VALUES",
        help='Swept config key with values "start:stop:step" (stop included) or "a,b,c". Repeat for a grid.',
    )
    parser.add_argument(
        "--combo",
        action="append",
        default=[],
        metavar="KEY=VALUE,...",
        help="One grid cell setting several keys. Repeat for more cells; replaces --sweep.",
    )
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="Fixed override, not written to the CSV."
    )
    parser.add_argument(
        "--from-repo-config",
        action="append",
        default=[],
        metavar="KEY",
        help="Take this key from the current repo config instead of the saved run config.",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Tests per run and grid cell (default 3).")
    parser.add_argument("--list", action="store_true", help="Print the progress per run and exit.")
    parser.add_argument(
        "--collect", metavar="CSV", help="Write the rows of the runs and grid cells to CSV, replacing it, and exit."
    )
    args = parser.parse_args()

    run_folders = [os.path.abspath(os.path.expanduser(r.rstrip("/"))) for r in args.runs]
    for run_folder in run_folders:
        if not os.path.exists(os.path.join(run_folder, "config.yaml")):
            raise SystemExit(f"{run_folder} has no config.yaml.")
    keys, cells = build_grid(args.sweep, args.combo)
    set_overrides = {k: parse_value(v) for k, v in map(parse_assignment, args.set)}
    header = ["algo", "env", "postfix", "version", *keys, "value"]
    outputs = {run_folder: args.output.replace("{run}", run_folder) for run_folder in run_folders}
    # The rows of a run are identified by its folder name, so run folders of the same name need their own output.
    seen: dict[tuple[str, RunKey], str] = {}
    for run_folder in run_folders:
        key = (outputs[run_folder], parse_run_folder_name(os.path.basename(run_folder)))
        if key in seen and seen[key] != run_folder:
            raise SystemExit(
                f"{seen[key]} and {run_folder} have the same name and output {outputs[run_folder]}; "
                'use "{run}" in --output.'
            )
        seen[key] = run_folder
    writing = not (args.list or args.collect)
    if writing:
        for output in dict.fromkeys(outputs.values()):
            remove_cut_off_test(output, EPISODES_PER_TEST)
    rows = {output: read_output(output, header, EPISODES_PER_TEST) for output in dict.fromkeys(outputs.values())}

    if args.collect:
        cell_keys = {tuple(str(cell[k]) for k in keys) for cell in cells}
        run_keys = {parse_run_folder_name(os.path.basename(run_folder)) for run_folder in run_folders}
        df = pd.concat(rows.values(), ignore_index=True)
        in_runs = [tuple(r) in run_keys for r in df[header[:4]].itertuples(index=False)]
        in_grid = [tuple(r) in cell_keys for r in df[keys].itertuples(index=False)] if keys else [True] * len(df)
        df = df[[a and b for a, b in zip(in_runs, in_grid)]]
        df.to_csv(args.collect, index=False)
        print(f"Wrote {len(df)} rows to {args.collect}.")
        return

    # Number of tests still to run per run folder and grid cell.
    plan: list[tuple[str, RunKey, dict[str, Any], int]] = []
    for run_folder in run_folders:
        run_key = parse_run_folder_name(os.path.basename(run_folder))
        done = count_done_rows(rows[outputs[run_folder]])
        for cell in cells:
            n_done = done.get((*run_key, *(str(cell[k]) for k in keys)), 0) // EPISODES_PER_TEST
            plan.append((run_folder, run_key, cell, max(0, args.repeats - n_done)))
    total = len(cells) * args.repeats
    print(f"{len(run_folders)} runs x {len(cells)} grid cells x {args.repeats} tests x {EPISODES_PER_TEST} episodes")
    n_remaining_all = 0
    for run_folder in run_folders:
        remaining = sum(n for folder, _, _, n in plan if folder == run_folder)
        n_remaining_all += remaining
        print(f"  {os.path.basename(run_folder)}: {total - remaining}/{total} tests done")
    print(f"Total: {len(run_folders) * total - n_remaining_all}/{len(run_folders) * total} tests done")
    if not writing:
        return

    configs: dict[str, DictConfig] = {}
    n_failed = 0
    for run_folder, run_key, cell, n_remaining in plan:
        if n_remaining == 0:
            continue
        output = outputs[run_folder]
        if not os.path.exists(output) or os.path.getsize(output) == 0:
            os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
            with open(output, "w") as f:
                f.write(",".join(header) + "\n")
        if run_folder not in configs:
            configs[run_folder] = load_run_config(run_folder, set_overrides, args.from_repo_config)
        for test_idx in range(args.repeats - n_remaining, args.repeats):
            returns = test_with_retries(configs[run_folder], cell, run_folder, EPISODES_PER_TEST, test_idx)
            if not returns:
                # The rows of a cell are its tests 0, 1, ... in order, so the later tests wait for the failed one.
                logger.error(f"Leaving the remaining tests of {run_folder} with {cell} to the next start.")
                n_failed += 1
                break
            prefix = ",".join([*run_key, *(str(cell[k]) for k in keys)])
            # A test is written in one piece and synced to disk once finished.
            with open(output, "a") as f:
                f.write("".join(f"{prefix},{r}\n" for r in returns))
                f.flush()
                os.fsync(f.fileno())
    if n_failed:
        raise SystemExit(f"{n_failed} grid cell(s) failed all attempts; run the command again to retry them.")


if __name__ == "__main__":
    main()
