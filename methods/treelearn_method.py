"""
TreeLearn method adapter.

Wraps the TreeLearn pipeline (https://github.com/ecker-lab/TreeLearn) for use
inside the benchmarking framework.  The adapter writes the input point cloud
to a temporary LAS file, runs the full TreeLearn pipeline in that temp
directory, reads back the NPZ output, and returns tree centroid locations.

Requires:
  - A TreeLearn repository checkout (set treelearn_repo in config).
  - CUDA GPU (the pipeline calls .cuda() internally).
  - Model weights file (set model_checkpoint in config).

Config keys (nested under method.params in YAML):

  Required:
    model_checkpoint : str   Absolute path to the .pth model weights file.
    treelearn_repo   : str   Absolute path to the TreeLearn repo root.
                             Must contain tree_learn/ package and
                             tools/pipeline/pipeline.py.

  Inference:
    batch_size    : int    Dataloader batch size              (default: 1)
    num_workers   : int    Dataloader workers                 (default: 2)
    fp16          : bool   Half-precision inference           (default: True)

  Tiling / voxelisation:
    voxel_size    : float  Voxel size in metres               (default: 0.1)
    inner_edge    : float  Inner tile half-edge (m)           (default: 8)
    outer_edge    : float  Outer tile half-edge (m)           (default: 13.5)
    stride        : float  Tile stride fraction [0-1]         (default: 0.5)
    search_radius_features : float  PCA radius for verticality (default: 0.6)

  Clustering (grouping):
    tree_conf_thresh : float  Min semantic confidence         (default: 0.5)
    tau_vert         : float  Min verticality for clustering  (default: 0.6)
    tau_off          : float  Max z-offset from base          (default: 4)
    tau_group        : float  Grouping radius (m)             (default: 0.15)
    tau_min          : int    Min cluster size (pts)          (default: 50)
    use_hdbscan      : bool   Use HDBSCAN vs DBSCAN           (default: True)
"""
import importlib.util
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from methods.base_method import BaseMethod, DetectionResult
from methods.method_registry import register_method
from pc_io.pointcloud_io import write_las


@register_method("treelearn")
class TreeLearnMethod(BaseMethod):

    def run(self, pointcloud: np.ndarray) -> DetectionResult:
        p = self.config

        model_checkpoint = p.get("model_checkpoint")
        if not model_checkpoint:
            raise ValueError(
                "TreeLearn requires 'model_checkpoint' in config — "
                "set it to the absolute path of the .pth weights file."
            )

        treelearn_repo = p.get("treelearn_repo")
        if not treelearn_repo:
            raise ValueError(
                "TreeLearn requires 'treelearn_repo' in config — "
                "set it to the root directory of the TreeLearn repository."
            )
        treelearn_repo = str(treelearn_repo)

        # Add the repo root to sys.path so `tree_learn` package is importable
        if treelearn_repo not in sys.path:
            sys.path.insert(0, treelearn_repo)

        # Import the pipeline function via importlib (it lives in tools/pipeline/,
        # which is not a proper package, so we can't use a normal import)
        run_pipeline = _import_treelearn_pipeline(treelearn_repo)

        save_outputs = p.get("save_outputs", False)
        outputs_dir  = p.get("outputs_dir")
        scene_id     = p.get("_scene_id", "scene")

        t0 = time.time()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            forest_dir = tmpdir / "forest"
            forest_dir.mkdir()
            in_las = forest_dir / "scene.las"

            # Write the raw point cloud to LAS.  The pipeline centers
            # coordinates internally, so we pass them as-is.
            # write_las uses xyz.min as offset → full 1 mm precision even
            # for large UTM coordinates.
            write_las(in_las, pointcloud)

            config = _build_munch_config(p, in_las, model_checkpoint, save_laz=save_outputs)
            run_pipeline(config)

            # The pipeline saves <tmpdir>/results/full_forest/scene.npz
            out_npz = tmpdir / "results" / "full_forest" / "scene.npz"
            data    = np.load(str(out_npz))
            coords  = data["points"].astype(np.float64)   # (N,3) — UTM frame
            labels  = data["labels"].astype(np.int32)     # (N,)  — 0 = non-tree

            # Copy the segmented LAZ to the output directory before the
            # temporary directory is deleted.  The LAZ contains XYZ + treeID
            # (uint32) and classification fields — ready for CloudCompare.
            if save_outputs and outputs_dir:
                out_laz = tmpdir / "results" / "full_forest" / "scene.laz"
                if out_laz.exists():
                    dest = Path(outputs_dir) / f"{scene_id}.laz"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(out_laz), str(dest))
                    print(f"    Saved segmented cloud → {dest}")
                else:
                    print(f"    [WARN] Expected LAZ not found: {out_laz}")

        locations = _labels_to_locations(coords, labels)

        return DetectionResult(
            detected_locations=locations,
            instance_labels=labels,
            metadata={"runtime_s": time.time() - t0, "method": "treelearn"},
        )

    @property
    def name(self) -> str:
        return "treelearn"


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def _import_treelearn_pipeline(treelearn_repo: str):
    """Load run_treelearn_pipeline from tools/pipeline/pipeline.py."""
    pipeline_py = Path(treelearn_repo) / "tools" / "pipeline" / "pipeline.py"
    if not pipeline_py.exists():
        raise ImportError(
            f"Cannot find TreeLearn pipeline at {pipeline_py}. "
            "Check that 'treelearn_repo' points to the correct directory."
        )
    spec   = importlib.util.spec_from_file_location("treelearn_pipeline", pipeline_py)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_treelearn_pipeline


def _build_munch_config(p: dict, in_las: Path, model_checkpoint: str, save_laz: bool = False):
    """Build the Munch config expected by run_treelearn_pipeline."""
    from munch import Munch

    voxel_size = p.get("voxel_size", 0.1)
    inner_edge = p.get("inner_edge", 8)
    outer_edge = p.get("outer_edge", 13.5)
    stride     = p.get("stride", 0.5)

    return Munch.fromDict({
        "forest_path": str(in_las),
        "pretrain":    str(model_checkpoint),
        "fp16":        p.get("fp16", True),
        "tile_generation": True,

        # Model architecture — mirrors the defaults in model.yaml
        # spatial_shape is a technicality; [500,500,1000] avoids zero-size errors
        "model": {
            "kernel_size":              3,
            "channels":                 32,
            "num_blocks":               7,
            "use_feats":                False,
            "use_coords":               False,
            "dim_coord":                3,
            "dim_feat":                 1,
            "max_num_points_per_voxel": 3,
            "fixed_modules":            [],
            "spatial_shape":            [500, 500, 1000],
            "voxel_size":               voxel_size,
        },

        # Dataset — data_root is overwritten by the pipeline after tile generation
        "dataset_test": {
            "training":                 False,
            "data_root":                "",
            "inner_square_edge_length": inner_edge,
        },

        "dataloader": {
            "batch_size":  p.get("batch_size", 1),
            "num_workers": p.get("num_workers", 2),
        },

        # Tiling / voxelisation — mirrors sample_generation.yaml defaults
        "sample_generation": {
            "voxel_size":             voxel_size,
            "search_radius_features": p.get("search_radius_features", 0.6),
            "inner_edge":             inner_edge,
            "outer_edge":             outer_edge,
            "stride":                 stride,
            "sample_generator": {
                "n_neigh_sor":   None,
                "multiplier_sor": None,
                "rad":            None,
                "npoints_rad":    None,
            },
        },

        # Clustering — mirrors grouping.yaml defaults
        "grouping": {
            "tree_conf_thresh": p.get("tree_conf_thresh", 0.5),
            "tau_vert":         p.get("tau_vert",         0.6),
            "tau_off":          p.get("tau_off",          4),
            "tau_group":        p.get("tau_group",        0.15),
            "tau_min":          p.get("tau_min",          50),
            "use_hdbscan":      p.get("use_hdbscan",      True),
        },

        # Shape — outer_remove=None disables edge cropping
        "shape_cfg": {
            "outer_remove": None,
            "alpha":        0.6,
            "buffer_size_to_determine_edge_trees": 0.3,
        },

        # Output — always save NPZ for reading back; add LAZ when save_laz=True
        # so the segmented forest (XYZ + treeID + classification) is preserved
        # for CloudCompare visualisation before the temp directory is deleted.
        "save_cfg": {
            "save_formats":   ["npz", "laz"] if save_laz else ["npz"],
            "save_treewise":  False,
            "save_pointwise": False,
            "return_type":    "voxelized_and_filtered",
            "results_dir":    "results",
        },
    })


def _labels_to_locations(coords: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute XY centroid per tree instance (labels > 0)."""
    unique = np.unique(labels)
    unique = unique[unique > 0]
    if len(unique) == 0:
        return np.empty((0, 2), dtype=np.float64)
    return np.stack(
        [coords[labels == uid, :2].mean(axis=0) for uid in unique],
        axis=0,
    ).astype(np.float64)