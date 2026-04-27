"""Optional per-scene top-down visualization of GT vs detections."""
from __future__ import annotations
from pathlib import Path
import numpy as np


def plot_scene(
    scene_id: str,
    pointcloud: np.ndarray,
    gt_locations: np.ndarray,
    det_locations: np.ndarray,
    matched_gt: list,
    matched_det: list,
    output_path: Path | None = None,
) -> None:
    """
    2D top-down scatter plot of GT vs detected tree locations.

    Legend:
      Green  circles   = matched GT (TP)
      Red    circles   = unmatched GT (FN)
      Blue   triangles = matched detections (TP)
      Orange triangles = unmatched detections (FP)
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping visualization.")
        return

    fig, ax = plt.subplots(figsize=(10, 10))

    # Background point cloud (sub-sampled for speed)
    bg = pointcloud
    if len(pointcloud) > 50_000:
        idx = np.random.choice(len(pointcloud), 50_000, replace=False)
        bg = pointcloud[idx]
    ax.scatter(bg[:, 0], bg[:, 1], s=0.5, c="lightgray", alpha=0.3, rasterized=True)

    matched_gt_set  = set(matched_gt)
    matched_det_set = set(matched_det)
    unmatched_gt    = [i for i in range(len(gt_locations))  if i not in matched_gt_set]
    unmatched_det   = [i for i in range(len(det_locations)) if i not in matched_det_set]

    if matched_gt:
        locs = gt_locations[matched_gt]
        ax.scatter(locs[:, 0], locs[:, 1], s=60, c="green",  marker="o",
                   label=f"GT matched / TP ({len(matched_gt)})", zorder=4)
    if unmatched_gt:
        locs = gt_locations[unmatched_gt]
        ax.scatter(locs[:, 0], locs[:, 1], s=60, c="red",    marker="o",
                   label=f"GT unmatched / FN ({len(unmatched_gt)})", zorder=4)
    if matched_det:
        locs = det_locations[matched_det]
        ax.scatter(locs[:, 0], locs[:, 1], s=60, c="blue",   marker="^",
                   label=f"Det matched / TP ({len(matched_det)})", zorder=5)
    if unmatched_det:
        locs = det_locations[unmatched_det]
        ax.scatter(locs[:, 0], locs[:, 1], s=60, c="orange", marker="^",
                   label=f"Det unmatched / FP ({len(unmatched_det)})", zorder=5)

    ax.set_title(f"Scene: {scene_id}")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.legend(loc="upper right")
    ax.set_aspect("equal")
    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Plot → {output_path}")
    else:
        plt.show()
    plt.close(fig)
