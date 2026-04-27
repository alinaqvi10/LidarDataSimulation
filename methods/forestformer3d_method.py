"""
ForestFormer3D pre-computed results adapter.

Reads instance segmentation results produced by ForestFormer3D (stored as PLY
files with an `instance_pred` scalar field) instead of running the model.
Use this when inference has already been run and
you only need to benchmark the outputs.

Config keys (nested under method.params in YAML):

  Required:
    ply_predictions_dir : str   Path to the folder containing ForestFormer3D
                                output PLY files.  Each file must have the
                                scalar field `instance_pred` (int) where
                                values > 0 identify individual tree instances.

  Optional:
    min_instance_label  : int   Minimum instance_pred value treated as a tree
                                instance.  Default: 1.  Useful if label 0 is
                                used for ground rather than -1.

Filename matching:
  The method looks for a PLY whose stem *starts with* the scene_id supplied by
  the experiment runner.  For example, scene_id "LP_01" matches
  "LP_01fixedname_round2.ply".  An exact stem match takes priority if one
  exists.
"""
import time
from pathlib import Path

import numpy as np

from methods.base_method import BaseMethod, DetectionResult
from methods.method_registry import register_method


@register_method("forestformer3d")
class ForestFormer3DMethod(BaseMethod):

    def run(self, pointcloud: np.ndarray) -> DetectionResult:  # noqa: ARG002
        p = self.config

        ply_dir = p.get("ply_predictions_dir")
        if not ply_dir:
            raise ValueError(
                "ForestFormer3D requires 'ply_predictions_dir' in config — "
                "set it to the folder containing the pre-computed PLY files."
            )
        ply_dir = Path(ply_dir)
        if not ply_dir.exists():
            raise FileNotFoundError(f"ply_predictions_dir not found: {ply_dir}")

        scene_id = p.get("_scene_id", "scene")
        min_label = int(p.get("min_instance_label", 1))

        ply_path = _find_ply(ply_dir, scene_id)
        print(f"    Reading pre-computed PLY: {ply_path.name}")

        t0 = time.time()
        coords, instance_labels = _read_ply_instances(ply_path)
        locations = _labels_to_locations(coords, instance_labels, min_label)
        elapsed = time.time() - t0

        return DetectionResult(
            detected_locations=locations,
            instance_labels=instance_labels,
            metadata={
                "runtime_s": elapsed,
                "method": "forestformer3d",
                "ply_file": str(ply_path),
                "n_tree_instances": len(locations),
            },
        )

    @property
    def name(self) -> str:
        return "forestformer3d"


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def _find_ply(ply_dir: Path, scene_id: str) -> Path:
    """Return the PLY file for scene_id; exact stem match preferred, then prefix."""
    candidates = list(ply_dir.glob("*.ply"))
    # Exact match first
    for p in candidates:
        if p.stem == scene_id:
            return p
    # Prefix match
    prefix_matches = [p for p in candidates if p.stem.startswith(scene_id)]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if len(prefix_matches) > 1:
        raise FileNotFoundError(
            f"Ambiguous PLY matches for scene '{scene_id}' in {ply_dir}: "
            + ", ".join(p.name for p in sorted(prefix_matches))
        )
    raise FileNotFoundError(
        f"No PLY file found for scene '{scene_id}' in {ply_dir}.\n"
        f"Available files: {[p.name for p in sorted(candidates)]}"
    )


def _read_ply_instances(ply_path: Path):
    """Read xyz and instance_pred from a ForestFormer3D PLY file."""
    import open3d as o3d
    pcd = o3d.t.io.read_point_cloud(str(ply_path))
    coords = pcd.point["positions"].numpy().astype(np.float64)   # (N, 3)
    labels = pcd.point["instance_pred"].numpy().ravel().astype(np.int32)  # (N,)
    return coords, labels


def _labels_to_locations(
    coords: np.ndarray,
    labels: np.ndarray,
    min_label: int,
) -> np.ndarray:
    """Compute XY centroid per tree instance (labels >= min_label)."""
    unique = np.unique(labels)
    unique = unique[unique >= min_label]
    if len(unique) == 0:
        return np.empty((0, 2), dtype=np.float64)
    return np.stack(
        [coords[labels == uid, :2].mean(axis=0) for uid in unique],
        axis=0,
    ).astype(np.float64)
