"""
3DFin method adapter.

3DFin detects and measures tree stems from TLS/ALS point clouds.
https://github.com/3DFin/3DFin  |  pip install three_d_fin

Root cause of CC vs Python discrepancy
---------------------------------------
CloudCompare automatically applies a global coordinate shift when loading a
LAS file with large UTM coordinates (e.g. Y ~ 3,183,000 m).  This centers the
cloud to a ~0-50 m local frame before passing it to 3DFin.

Without centering, a Y coordinate of 3,183,259 m stored as float32 has only
25 cm precision — far coarser than the 2 cm voxel size used in 3DFin's
verticality clustering.  The result is that many distinct points collapse into
the same voxel, drastically reducing detected stems (73 vs 200 for CC).

The fix applied here:
  1. read_pointcloud already returns float64 (no precision loss on read).
  2. Before writing the temp LAS, we subtract the coordinate minimum (the
     global shift CC applies).  The stored LAS then has small, centered coords
     with 1 mm precision — matching what CC processes internally.
  3. After processing, the global shift is added back to the output locations
     so they are in the original UTM coordinate frame for evaluation.

Config keys (nested under method.params in YAML):

  Basic:
    upper_limit    : float  upper stripe height in metres      (default: 3.5)
    lower_limit    : float  lower stripe height in metres      (default: 0.7)
    res_cloth      : float  cloth resolution for DTM (m)       (default: 0.45)
    is_normalized  : bool   True if cloud has a Z0 scalar field (default: False)
    z0_name        : str    name of the Z0 field when is_normalized=True

  Advanced:
    minimum_height      : float  lowest DBH section height (m)  (default: 0.3)
    maximum_height      : float  highest DBH section height (m) (default: 25.0)
                                 NOTE: must be >> minimum_height; at least 2
                                 sections needed (spacing = section_len = 0.2 m)
    stem_search_diameter: float  search diameter around axes (m) (default: 2.0)
    maximum_diameter    : float  max expected stem diameter (m)  (default: 1.0)

  Expert (tune when detection is poor):
    number_of_points    : int    min cluster size in stripe DBSCAN (default: 1000)
                                 decrease (e.g. 200-500) for sparse / small plots
    verticality_scale_stripe: float  PCA radius for verticality (default: 0.1)
    height_range        : float  min vertical extent of stripe [0-1] (default: 0.7)
"""
from __future__ import annotations
import shutil
import tempfile
import time
from pathlib import Path
import numpy as np

from methods.base_method import BaseMethod, DetectionResult
from methods.method_registry import register_method
from pc_io.pointcloud_io import write_las


@register_method("fin3d")
class Fin3DMethod(BaseMethod):

    def run(self, pointcloud: np.ndarray) -> DetectionResult:
        try:
            from three_d_fin.processing.standalone_processing import StandaloneLASProcessing
            from three_d_fin.processing.configuration import (
                FinConfiguration,
                BasicParameters,
                AdvancedParameters,
                ExpertParameters,
                MiscParameters,
            )
        except ImportError as e:
            raise ImportError(
                "3DFin is not installed. Run: pip install three_d_fin"
            ) from e

        p = self.config

        # Validate section count early to give a clear error
        min_h = p.get("minimum_height", 0.3)
        max_h = p.get("maximum_height", 25.0)
        sec_l = p.get("section_len", 0.2)
        if len(np.arange(min_h, max_h, sec_l)) < 2:
            raise ValueError(
                f"3DFin needs at least 2 sections but got "
                f"{len(np.arange(min_h, max_h, sec_l))} "
                f"(minimum_height={min_h}, maximum_height={max_h}, section_len={sec_l}). "
                f"Increase maximum_height (e.g. 25.0)."
            )

        t0 = time.time()

        # ------------------------------------------------------------------ #
        # Apply global shift — mirrors CC's automatic coordinate centering.   #
        # Brings large UTM coords (Y ~ 3,183,000 m) to a local 0-50 m frame  #
        # so the stored LAS has 1 mm precision instead of 25 cm (float32).   #
        # ------------------------------------------------------------------ #
        global_shift = pointcloud[:, :3].min(axis=0)   # (3,) float64
        pc_local = pointcloud.copy()
        pc_local[:, 0] -= global_shift[0]
        pc_local[:, 1] -= global_shift[1]
        pc_local[:, 2] -= global_shift[2]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir   = Path(tmpdir)
            in_las   = tmpdir / "input.las"
            out_dir  = tmpdir / "output"
            out_dir.mkdir()

            write_las(in_las, pc_local, offset=np.zeros(3))

            basic = BasicParameters(
                upper_limit          = p.get("upper_limit",          3.5),
                lower_limit          = p.get("lower_limit",          0.7),
                res_cloth            = p.get("res_cloth",            0.45),
                number_of_iterations = p.get("number_of_iterations", 2),
                z0_name              = p.get("z0_name",             "Z0"),
            )
            advanced = AdvancedParameters(
                minimum_height       = min_h,
                maximum_height       = max_h,
                stem_search_diameter = p.get("stem_search_diameter",  2.0),
                maximum_diameter     = p.get("maximum_diameter",      1.0),
            )
            expert = ExpertParameters(
                number_of_points         = p.get("number_of_points",         1000),
                verticality_scale_stripe = p.get("verticality_scale_stripe",  0.1),
                height_range             = p.get("height_range",              0.7),
            )
            misc = MiscParameters(
                is_normalized = p.get("is_normalized", False),
                input_file    = in_las,
                output_dir    = out_dir,
            )
            config = FinConfiguration(
                basic=basic, advanced=advanced, expert=expert, misc=misc
            )

            processor = StandaloneLASProcessing(config)
            processor.process()

            locator_file = out_dir / "input_tree_locator.las"
            labeled_file = out_dir / "input_tree_ID_dist_axes.las"

            # Read outputs and undo the global shift → back to UTM
            locations = self._read_tree_locations(locator_file, global_shift)
            labels    = self._read_tree_labels(labeled_file)

            # Optionally persist 3DFin outputs for CloudCompare visualization
            scene_id = p.get("_scene_id", "scene")
            if p.get("save_outputs", False) and p.get("outputs_dir"):
                self._save_cc_outputs(out_dir, scene_id, Path(p["outputs_dir"]))

        return DetectionResult(
            detected_locations=locations,
            instance_labels=labels,
            metadata={"runtime_s": time.time() - t0, "method": "fin3d"},
        )

    @staticmethod
    def _save_cc_outputs(out_dir: Path, scene_id: str, outputs_dir: Path) -> None:
        """Copy 3DFin output files to a persistent directory for CloudCompare."""
        dest = outputs_dir / scene_id
        dest.mkdir(parents=True, exist_ok=True)
        for src in out_dir.iterdir():
            # Rename: "input_tree_locator.las" → "{scene_id}_tree_locator.las"
            new_name = src.name.replace("input_", f"{scene_id}_", 1)
            shutil.copy2(src, dest / new_name)
        print(f"    3DFin outputs saved to: {dest}")

    @staticmethod
    def _read_tree_locations(locator_las: Path, global_shift: np.ndarray) -> np.ndarray:
        """Read XY from _tree_locator.las and restore UTM coordinates."""
        if not locator_las.exists():
            return np.empty((0, 2), dtype=np.float64)
        import laspy
        las = laspy.read(str(locator_las))
        x = np.array(las.x, dtype=np.float64) + global_shift[0]
        y = np.array(las.y, dtype=np.float64) + global_shift[1]
        return np.stack([x, y], axis=1)

    @staticmethod
    def _read_tree_labels(labeled_las: Path) -> np.ndarray | None:
        """Read per-point tree_ID from the enriched cloud output."""
        if not labeled_las.exists():
            return None
        import laspy
        las = laspy.read(str(labeled_las))
        if hasattr(las, "tree_ID"):
            return np.array(las.tree_ID, dtype=np.int32)
        return None

    @property
    def name(self) -> str:
        return "fin3d"
