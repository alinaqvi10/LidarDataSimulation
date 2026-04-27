"""Console, CSV, and JSON output for experiment results."""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd

from pipeline.experiment_result import AggregateResult, SceneResult


class Reporter:
    def __init__(self, cfg: dict):
        out_cfg = cfg.get("output", {})
        self.output_dir      = Path(out_cfg.get("dir", "./results"))
        self.formats         = out_cfg.get("formats", ["console"])
        self.experiment_name = cfg.get("experiment_name", "experiment")

    def write(self, agg: AggregateResult, scene_results: list[SceneResult]) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        df_scenes = self._scenes_to_df(scene_results)
        df_agg    = self._agg_to_df(agg)

        if "console" in self.formats:
            self._write_console(agg, df_scenes)
        if "csv" in self.formats:
            self._write_csv(df_scenes, df_agg)
        if "json" in self.formats:
            self._write_json(agg, scene_results)

    # ------------------------------------------------------------------ #
    # DataFrame builders                                                   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _scenes_to_df(results: list[SceneResult]) -> pd.DataFrame:
        rows = []
        for r in results:
            if r.failed:
                rows.append({
                    "scene_id":         r.scene_id,
                    "failed":           True,
                    "error":            r.error,
                    "n_gt":             None,
                    "n_det":            None,
                    "tp":               None,
                    "fp":               None,
                    "fn":               None,
                    "precision":        None,
                    "recall":           None,
                    "f1":               None,
                    "detection_rate":   None,
                    "n_pts_original":   r.n_points_original,
                    "n_pts_processed":  r.n_points_processed,
                    "runtime_s":        None,
                })
            else:
                rows.append({
                    "scene_id":         r.scene_id,
                    "failed":           False,
                    "error":            "",
                    "n_gt":             r.metrics.n_gt,
                    "n_det":            r.metrics.n_det,
                    "tp":               r.metrics.tp,
                    "fp":               r.metrics.fp,
                    "fn":               r.metrics.fn,
                    "precision":        round(r.metrics.precision,     4),
                    "recall":           round(r.metrics.recall,        4),
                    "f1":               round(r.metrics.f1,            4),
                    "detection_rate":   round(r.metrics.detection_rate, 4),
                    "n_pts_original":   r.n_points_original,
                    "n_pts_processed":  r.n_points_processed,
                    "runtime_s":        round(r.method_metadata.get("runtime_s", 0), 2),
                })
        return pd.DataFrame(rows)

    @staticmethod
    def _agg_to_df(agg: AggregateResult) -> pd.DataFrame:
        return pd.DataFrame([{
            "experiment":       agg.experiment_name,
            "method":           agg.method_name,
            "dataset":          agg.dataset_name,
            "downsample":       agg.downsample_strategy,
            "mean_precision":   round(agg.mean_precision,      4),
            "mean_recall":      round(agg.mean_recall,         4),
            "mean_f1":          round(agg.mean_f1,             4),
            "mean_det_rate":    round(agg.mean_detection_rate,  4),
            "total_tp":         agg.total_tp,
            "total_fp":         agg.total_fp,
            "total_fn":         agg.total_fn,
        }])

    # ------------------------------------------------------------------ #
    # Writers                                                              #
    # ------------------------------------------------------------------ #

    def _write_console(self, agg: AggregateResult, df: pd.DataFrame) -> None:
        try:
            from rich.console import Console
            from rich.table import Table
            from rich import box
            console = Console()
            console.rule(f"[bold green]{agg.experiment_name}")
            table = Table(box=box.SIMPLE_HEAD, show_footer=True)
            table.add_column("Scene",     footer="[bold]MEAN")
            table.add_column("GT",        justify="right")
            table.add_column("Det",       justify="right")
            table.add_column("TP",        justify="right")
            table.add_column("FP",        justify="right")
            table.add_column("FN",        justify="right")
            table.add_column("Precision", justify="right",
                             footer=f"[bold]{agg.mean_precision:.3f}")
            table.add_column("Recall",    justify="right",
                             footer=f"[bold]{agg.mean_recall:.3f}")
            table.add_column("F1",        justify="right",
                             footer=f"[bold]{agg.mean_f1:.3f}")
            for _, row in df.iterrows():
                if row["failed"]:
                    table.add_row(
                        f'[red]{row["scene_id"]}[/red]',
                        "[red]FAILED[/red]", "", "", "", "", "", "", "",
                    )
                else:
                    table.add_row(
                        str(row["scene_id"]),
                        str(row["n_gt"]),  str(row["n_det"]),
                        str(row["tp"]),    str(row["fp"]),    str(row["fn"]),
                        f'{row["precision"]:.3f}',
                        f'{row["recall"]:.3f}',
                        f'{row["f1"]:.3f}',
                    )
            console.print(table)
        except ImportError:
            print(f"\n{'='*70}")
            print(f"Experiment: {agg.experiment_name}  |  Method: {agg.method_name}")
            print(f"{'='*70}")
            print(df.to_string(index=False))
            print(
                f"\nMean  P={agg.mean_precision:.3f}  "
                f"R={agg.mean_recall:.3f}  "
                f"F1={agg.mean_f1:.3f}"
            )
            print(f"{'='*70}\n")

    def _write_csv(self, df_scenes: pd.DataFrame, df_agg: pd.DataFrame) -> None:
        name = self.experiment_name
        scenes_path = self.output_dir / f"{name}_scenes.csv"
        agg_path    = self.output_dir / f"{name}_aggregate.csv"
        df_scenes.to_csv(scenes_path, index=False)
        df_agg.to_csv(agg_path, index=False)
        print(f"CSV → {scenes_path}")
        print(f"CSV → {agg_path}")

    def _write_json(self, agg: AggregateResult, results: list[SceneResult]) -> None:
        data = {
            "experiment_name": agg.experiment_name,
            "method":          agg.method_name,
            "dataset":         agg.dataset_name,
            "aggregate": {
                "mean_precision":     agg.mean_precision,
                "mean_recall":        agg.mean_recall,
                "mean_f1":            agg.mean_f1,
                "mean_detection_rate": agg.mean_detection_rate,
                "total_tp":           agg.total_tp,
                "total_fp":           agg.total_fp,
                "total_fn":           agg.total_fn,
            },
            "scenes": [
                {
                    "scene_id":  r.scene_id,
                    "failed":    r.failed,
                    "error":     r.error if r.failed else None,
                    "tp":        r.metrics.tp        if not r.failed else None,
                    "fp":        r.metrics.fp        if not r.failed else None,
                    "fn":        r.metrics.fn        if not r.failed else None,
                    "precision": r.metrics.precision if not r.failed else None,
                    "recall":    r.metrics.recall    if not r.failed else None,
                    "f1":        r.metrics.f1        if not r.failed else None,
                    "n_gt":      r.metrics.n_gt      if not r.failed else None,
                    "n_det":     r.metrics.n_det     if not r.failed else None,
                    "runtime_s": r.method_metadata.get("runtime_s") if not r.failed else None,
                }
                for r in results
            ],
        }
        out = self.output_dir / f"{self.experiment_name}_results.json"
        out.write_text(json.dumps(data, indent=2))
        print(f"JSON → {out}")
