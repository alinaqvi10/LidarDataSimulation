"""Dataclasses for per-scene and aggregate experiment results."""
from __future__ import annotations
from dataclasses import dataclass, field
from evaluation.metrics import EvalMetrics


@dataclass
class SceneResult:
    scene_id: str
    metrics: EvalMetrics | None  # None when failed=True
    method_metadata: dict = field(default_factory=dict)
    n_points_original: int = 0
    n_points_processed: int = 0
    failed: bool = False
    error: str = ""


@dataclass
class AggregateResult:
    experiment_name: str
    method_name: str
    dataset_name: str
    downsample_strategy: str
    downsample_params: dict
    scene_results: list[SceneResult] = field(default_factory=list)

    # Macro-averaged across scenes
    mean_precision: float = 0.0
    mean_recall: float = 0.0
    mean_f1: float = 0.0
    mean_detection_rate: float = 0.0
    total_tp: int = 0
    total_fp: int = 0
    total_fn: int = 0
