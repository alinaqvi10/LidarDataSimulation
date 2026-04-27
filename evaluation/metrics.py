"""Detection metric computation (precision, recall, F1, detection rate)."""
from dataclasses import dataclass
import numpy as np
from evaluation.matcher import match_detections


@dataclass
class EvalMetrics:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    detection_rate: float   # TP / total GT trees  (identical to recall)
    n_gt: int
    n_det: int


def compute_metrics(
    gt_locs: np.ndarray,
    det_locs: np.ndarray,
    threshold: float = 2.0,
) -> EvalMetrics:
    """
    Compute detection metrics for a single scene.

    Args:
        gt_locs   : (M, 2) ground-truth XY positions
        det_locs  : (K, 2) detected XY positions
        threshold : match radius in metres
    """
    matched_gt, matched_det, unmatched_gt, unmatched_det = match_detections(
        gt_locs, det_locs, threshold
    )

    tp = len(matched_gt)
    fp = len(unmatched_det)
    fn = len(unmatched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return EvalMetrics(
        tp=tp, fp=fp, fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        detection_rate=recall,
        n_gt=len(gt_locs),
        n_det=len(det_locs),
    )
