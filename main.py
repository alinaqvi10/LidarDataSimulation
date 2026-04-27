"""
CLI entry point for the tree segmentation benchmarking pipeline.

Basic usage:
    python main.py --config configs/experiments/example.yaml

Sweep a parameter across multiple values:
    python main.py --config configs/experiments/example.yaml \\
                   --sweep preprocessing.downsample.voxel_size 0.05,0.1,0.2,0.4

List available methods / datasets:
    python main.py --list-methods
    python main.py --list-datasets
"""
import argparse
import copy
import sys
from pathlib import Path

import yaml

from pipeline.experiment_runner import ExperimentRunner, ExperimentConfig
from pclpreprocessing.downsampler import DownsampleStrategy
from results.reporter import Reporter


# ------------------------------------------------------------------ #
# Config helpers                                                       #
# ------------------------------------------------------------------ #

def _nested_set(d: dict, key_path: str, value) -> dict:
    keys = key_path.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value
    return d


def _parse_scalar(s: str):
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


def build_sweep_configs(base: dict, sweep_arg) -> list[dict]:
    """Expand --sweep KEY val1,val2,... into a list of config dicts."""
    if sweep_arg is None:
        return [base]
    key, values_str = sweep_arg
    values = [_parse_scalar(v.strip()) for v in values_str.split(",")]
    configs = []
    for v in values:
        cfg = copy.deepcopy(base)
        _nested_set(cfg, key, v)
        short_key = key.split(".")[-1]
        cfg["experiment_name"] = f"{cfg.get('experiment_name', 'exp')}__{short_key}_{v}"
        configs.append(cfg)
    return configs


def config_to_experiment_cfg(cfg: dict) -> ExperimentConfig:
    ds_cfg   = cfg.get("dataset", {})
    mth_cfg  = cfg.get("method", {})
    pre_cfg  = cfg.get("preprocessing", {}).get("downsample", {})
    eval_cfg = cfg.get("evaluation", {})
    out_cfg  = cfg.get("output", {})
    mout_cfg = cfg.get("method_outputs", {})

    return ExperimentConfig(
        experiment_name     = cfg.get("experiment_name", "experiment"),
        dataset_name        = ds_cfg["name"],
        dataset_root        = Path(ds_cfg["root"]),
        dataset_config      = ds_cfg.get("config", {}),
        method_name         = mth_cfg["name"],
        method_config       = mth_cfg.get("params", {}),
        downsample_strategy = pre_cfg.get("strategy", DownsampleStrategy.NONE),
        downsample_params   = {k: v for k, v in pre_cfg.items() if k != "strategy"},
        match_threshold     = eval_cfg.get("match_threshold", 2.0),
        output_dir          = Path(out_cfg.get("dir", "./results")),
        output_formats      = out_cfg.get("formats", ["console"]),
        save_method_outputs = mout_cfg.get("save_outputs", False),
        method_outputs_dir  = Path(mout_cfg["outputs_dir"]) if mout_cfg.get("outputs_dir") else None,
    )


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tree segmentation benchmarking pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config",  help="Path to experiment YAML config")
    parser.add_argument(
        "--sweep", nargs=2, metavar=("KEY", "VALUES"),
        help="Sweep a config key: --sweep preprocessing.downsample.voxel_size 0.05,0.1,0.2",
    )
    parser.add_argument("--list-methods",  action="store_true",
                        help="Print registered segmentation methods and exit")
    parser.add_argument("--list-datasets", action="store_true",
                        help="Print registered dataset adapters and exit")
    args = parser.parse_args()

    if args.list_methods:
        import methods
        from methods.method_registry import list_methods
        print("Available methods:", list_methods())
        sys.exit(0)

    if args.list_datasets:
        import datasets
        from datasets.dataset_registry import list_datasets
        print("Available datasets:", list_datasets())
        sys.exit(0)

    if not args.config:
        parser.print_help()
        sys.exit(1)

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"Config not found: {cfg_path}", file=sys.stderr)
        sys.exit(1)

    base_cfg = yaml.safe_load(cfg_path.read_text())
    configs  = build_sweep_configs(base_cfg, args.sweep)

    all_agg = []
    for cfg in configs:
        name = cfg.get("experiment_name", "experiment")
        print(f"\n{'='*60}")
        print(f"Experiment : {name}")
        print(f"Method     : {cfg['method']['name']}")
        print(f"Dataset    : {cfg['dataset']['name']}  ({cfg['dataset']['root']})")
        ds_strat = cfg.get("preprocessing", {}).get("downsample", {}).get("strategy", "none")
        print(f"Downsample : {ds_strat}")
        print(f"{'='*60}")

        exp_cfg = config_to_experiment_cfg(cfg)
        runner  = ExperimentRunner(exp_cfg)
        results = runner.run()
        agg     = runner.aggregate(results)
        all_agg.append(agg)

        Reporter(cfg).write(agg, results)

    if len(all_agg) > 1:
        _print_sweep_summary(all_agg)


def _print_sweep_summary(all_agg) -> None:
    print(f"\n{'='*72}")
    print("SWEEP SUMMARY")
    print(f"{'='*72}")
    print(f"{'Experiment':<44} {'P':>6} {'R':>6} {'F1':>6} {'DR':>6}")
    print("-" * 72)
    for agg in all_agg:
        print(
            f"{agg.experiment_name:<44} "
            f"{agg.mean_precision:>6.3f} "
            f"{agg.mean_recall:>6.3f} "
            f"{agg.mean_f1:>6.3f} "
            f"{agg.mean_detection_rate:>6.3f}"
        )


if __name__ == "__main__":
    main()
