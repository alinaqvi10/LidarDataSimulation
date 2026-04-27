"""Orchestrates a full experiment run: dataset → downsample → method → metrics."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from datasets.dataset_registry import get_dataset
from methods.method_registry import get_method
from pclpreprocessing.downsampler import DownsampleStrategy, downsample
from evaluation.matcher import match_detections
from evaluation.metrics import compute_metrics, EvalMetrics
from pipeline.experiment_result import SceneResult, AggregateResult


@dataclass
class ExperimentConfig:
    experiment_name: str
    dataset_name: str
    dataset_root: Path
    dataset_config: dict
    method_name: str
    method_config: dict
    downsample_strategy: str
    downsample_params: dict
    match_threshold: float
    output_dir: Path
    output_formats: list[str] = field(default_factory=lambda: ["console", "csv"])
    save_method_outputs: bool = False
    method_outputs_dir: Path | None = None


class ExperimentRunner:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        import datasets  # noqa: F401 — triggers @register_dataset
        import methods   # noqa: F401 — triggers @register_method
        self.dataset = get_dataset(
            cfg.dataset_name,
            root=cfg.dataset_root,
            config=cfg.dataset_config,
        )
        self.method = get_method(cfg.method_name, config=cfg.method_config)

    def run(self) -> list[SceneResult]:
        results = []
        total = len(self.dataset)

        for i, scene in enumerate(self.dataset, 1):
            print(f"  Scene {i}/{total}: {scene.scene_id}  ({len(scene.pointcloud):,} pts)")

            n_orig = len(scene.pointcloud)
            pc = downsample(
                scene.pointcloud,
                strategy=self.cfg.downsample_strategy,
                **self.cfg.downsample_params,
            )
            n_proc = len(pc)

            # Inject per-scene context into method config
            self.method.config["_scene_id"] = scene.scene_id
            self.method.config["save_outputs"] = self.cfg.save_method_outputs
            if self.cfg.method_outputs_dir:
                self.method.config["outputs_dir"] = str(self.cfg.method_outputs_dir)

            try:
                det = self.method.run(pc)
            except Exception as exc:
                print(f"    [FAILED] {scene.scene_id}: {exc}")
                results.append(SceneResult(
                    scene_id=scene.scene_id,
                    metrics=None,
                    n_points_original=n_orig,
                    n_points_processed=n_proc,
                    failed=True,
                    error=str(exc),
                ))
                continue

            # Get match indices and metrics in one pass
            matched_gt, matched_det, _, _ = match_detections(
                scene.gt_tree_locations,
                det.detected_locations,
                self.cfg.match_threshold,
            )
            metrics = _metrics_from_matches(
                matched_gt, matched_det,
                scene.gt_tree_locations, det.detected_locations,
            )

            result = SceneResult(
                scene_id=scene.scene_id,
                metrics=metrics,
                method_metadata=det.metadata,
                n_points_original=n_orig,
                n_points_processed=n_proc,
            )
            results.append(result)
            self._log_scene(metrics, n_orig, n_proc)

        return results

    def aggregate(self, results: list[SceneResult]) -> AggregateResult:
        """Macro-average metrics across all scenes, excluding failed ones."""
        agg = AggregateResult(
            experiment_name=self.cfg.experiment_name,
            method_name=self.cfg.method_name,
            dataset_name=self.cfg.dataset_name,
            downsample_strategy=self.cfg.downsample_strategy,
            downsample_params=self.cfg.downsample_params,
            scene_results=results,
        )
        ok = [r for r in results if not r.failed]
        if not ok:
            return agg

        n_failed = len(results) - len(ok)
        if n_failed:
            print(f"  Aggregate computed over {len(ok)}/{len(results)} scenes "
                  f"({n_failed} failed, excluded).")

        agg.mean_precision      = float(np.mean([r.metrics.precision      for r in ok]))
        agg.mean_recall         = float(np.mean([r.metrics.recall         for r in ok]))
        agg.mean_f1             = float(np.mean([r.metrics.f1             for r in ok]))
        agg.mean_detection_rate = float(np.mean([r.metrics.detection_rate for r in ok]))
        agg.total_tp = sum(r.metrics.tp for r in ok)
        agg.total_fp = sum(r.metrics.fp for r in ok)
        agg.total_fn = sum(r.metrics.fn for r in ok)
        return agg

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _log_scene(metrics: EvalMetrics, n_orig: int, n_proc: int) -> None:
        print(
            f"    GT={metrics.n_gt}  Det={metrics.n_det}  "
            f"TP={metrics.tp}  FP={metrics.fp}  FN={metrics.fn}  "
            f"P={metrics.precision:.3f}  R={metrics.recall:.3f}  F1={metrics.f1:.3f}  "
            f"pts: {n_proc:,}/{n_orig:,}"
        )

# ------------------------------------------------------------------ #
# Helper: build EvalMetrics directly from pre-computed match lists    #
# (avoids running match_detections a second time inside compute_metrics)
# ------------------------------------------------------------------ #

def _metrics_from_matches(
    matched_gt: list,
    matched_det: list,
    gt_locs: np.ndarray,
    det_locs: np.ndarray,
) -> EvalMetrics:
    tp = len(matched_gt)
    fp = len(det_locs) - tp
    fn = len(gt_locs)  - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return EvalMetrics(
        tp=tp, fp=fp, fn=fn,
        precision=precision, recall=recall, f1=f1,
        detection_rate=recall,
        n_gt=len(gt_locs), n_det=len(det_locs),
    )
