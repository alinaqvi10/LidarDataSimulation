"""GT ↔ detection spatial matching using the Hungarian algorithm."""
from typing import Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def match_detections(
    gt_locations: np.ndarray,
    det_locations: np.ndarray,
    distance_threshold: float = 2.0,
) -> Tuple[list, list, list, list]:
    """
    Match ground-truth trees to detections (Hungarian / optimal assignment).

    Args:
        gt_locations      : (M, 2) XY ground-truth positions
        det_locations     : (K, 2) XY detected positions
        distance_threshold: max allowable match distance in metres

    Returns:
        matched_gt_ids    : indices into gt_locations  (TP count = len)
        matched_det_ids   : indices into det_locations (TP count = len)
        unmatched_gt_ids  : unmatched GT indices (FN)
        unmatched_det_ids : unmatched det indices (FP)
    """
    if len(gt_locations) == 0 or len(det_locations) == 0:
        return (
            [],
            [],
            list(range(len(gt_locations))),
            list(range(len(det_locations))),
        )

    cost = cdist(gt_locations, det_locations, metric="euclidean")   # (M, K)
    row_ids, col_ids = linear_sum_assignment(cost)

    matched_gt, matched_det = [], []
    for r, c in zip(row_ids, col_ids):
        if cost[r, c] <= distance_threshold:
            matched_gt.append(int(r))
            matched_det.append(int(c))

    matched_gt_set  = set(matched_gt)
    matched_det_set = set(matched_det)
    unmatched_gt    = [i for i in range(len(gt_locations))  if i not in matched_gt_set]
    unmatched_det   = [i for i in range(len(det_locations)) if i not in matched_det_set]

    return matched_gt, matched_det, unmatched_gt, unmatched_det
