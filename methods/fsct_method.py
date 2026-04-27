"""
FSCT (Forest Structural Complexity Tool) method adapter.

Wraps the FSCT pipeline (https://github.com/SKrisanski/FSCT) for use inside
the benchmarking framework.  The adapter writes the input point cloud to a
temporary LAS file, runs the full FSCT pipeline in that temp directory, reads
back tree_data.csv for stem locations and tree_aware_cropped_point_cloud.las
for per-point instance labels.

Requires:
  - FSCT repository checkout (set fsct_repo in config).
  - Model weights at {fsct_repo}/model/model.pth
  - CUDA GPU recommended; set use_CPU_only: true for CPU-only inference.

Config keys (nested under method.params in YAML):

  Required:
    fsct_repo : str   Absolute path to the FSCT repository root.
                      Must contain scripts/run_tools.py and model/model.pth.

  Hardware:
    batch_size    : int    DL model batch size (must be ≥ 2)     (default: 2)
    num_cpu_cores : int    CPU threads, 0 = all available        (default: 0)
    use_CPU_only  : bool   Force CPU inference                   (default: False)

  Plot cropping (leave at defaults unless using circular plots):
    plot_radius        : float  Crop radius in metres, 0 = no crop  (default: 0)
    plot_radius_buffer : float  Extra buffer for tree-aware crop     (default: 0)

  Algorithm (tune when detection is poor):
    slice_thickness          : float  (default: 0.15)
    slice_increment          : float  (default: 0.05)
    height_percentile        : int    (default: 100)
    tree_base_cutoff_height  : float  (default: 5)
    ground_veg_cutoff_height : float  (default: 3)
    veg_sorting_range        : float  (default: 1.5)
    stem_sorting_range       : float  (default: 1)
"""
from __future__ import annotations
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from methods.base_method import BaseMethod, DetectionResult
from methods.method_registry import register_method
from pc_io.pointcloud_io import write_las


@register_method("fsct")
class FSCTMethod(BaseMethod):

    def run(self, pointcloud: np.ndarray) -> DetectionResult:
        p = self.config

        fsct_repo = p.get("fsct_repo")
        if not fsct_repo:
            raise ValueError(
                "FSCT requires 'fsct_repo' in config — "
                "set it to the root directory of the FSCT repository."
            )
        fsct_repo    = Path(fsct_repo)
        fsct_scripts = str(fsct_repo / "scripts")

        Preprocessing, SemanticSegmentation, PostProcessing, MeasureTree, \
            other_parameters = _import_fsct_stages(fsct_scripts)

        save_outputs = p.get("save_outputs", False)
        outputs_dir  = p.get("outputs_dir")
        scene_id     = p.get("_scene_id", "scene")

        t0 = time.time()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            in_las = tmpdir / "scene.las"
            write_las(in_las, pointcloud)

            # FSCT derives output_dir from input filename:
            #   {input_dir}/{stem}_FSCT_output/
            fsct_output_dir = tmpdir / "scene_FSCT_output"

            # Replicate the 0 → os.cpu_count() conversion that run_tools.FSCT()
            # normally applies before handing off to Preprocessing.
            # Passing 0 directly causes the multiprocessing pool to hang.
            num_cpu_cores = p.get("num_cpu_cores", 0) or os.cpu_count()

            parameters = dict(
                point_cloud_filename=str(in_las),
                plot_centre=None,
                plot_radius=p.get("plot_radius", 0),
                plot_radius_buffer=p.get("plot_radius_buffer", 0),
                batch_size=p.get("batch_size", 2),
                num_cpu_cores=12,
                use_CPU_only=p.get("use_CPU_only", False),
                slice_thickness=p.get("slice_thickness", 0.15),
                slice_increment=p.get("slice_increment", 0.05),
                sort_stems=1,
                height_percentile=p.get("height_percentile", 100),
                tree_base_cutoff_height=p.get("tree_base_cutoff_height", 5),
                generate_output_point_cloud=1,  # required for per-point instance labels
                ground_veg_cutoff_height=p.get("ground_veg_cutoff_height", 3),
                veg_sorting_range=p.get("veg_sorting_range", 1.5),
                stem_sorting_range=p.get("stem_sorting_range", 1),
                taper_measurement_height_min=0,
                taper_measurement_height_max=30,
                taper_measurement_height_increment=0.2,
                taper_slice_thickness=0.4,
                delete_working_directory=True,
                minimise_output_size_mode=0,
            )
            parameters.update(other_parameters)

            # FSCT's get_fsct_path() finds the model by searching os.getcwd()
            # for "FSCT" in the path.  We temporarily chdir into the scripts
            # directory so it can locate model/model.pth regardless of where
            # the benchmark is launched from.
            old_cwd = os.getcwd()
            try:
                os.chdir(fsct_scripts)
                preprocessing = Preprocessing(parameters)
                preprocessing.preprocess_point_cloud()
                del preprocessing

                sem_seg = SemanticSegmentation(parameters)
                sem_seg.inference()
                del sem_seg

                postproc = PostProcessing(parameters)
                postproc.process_point_cloud()
                del postproc

                measure = MeasureTree(parameters)
                measure.run_measurement_extraction()
                del measure
            finally:
                os.chdir(old_cwd)

            locations = _read_tree_locations(fsct_output_dir / "tree_data.csv")

            # Read per-point instance labels from the full segmented cloud
            labels = _read_instance_labels(
                fsct_output_dir / "tree_aware_cropped_point_cloud.las"
            )

            # Optionally copy the entire FSCT output directory to a persistent
            # location for CloudCompare visualisation.
            # tree_aware_cropped_point_cloud.las has XYZ + tree_id scalar —
            # open it in CloudCompare and colour by the "tree_id" scalar field.
            if save_outputs and outputs_dir and fsct_output_dir.exists():
                dest = Path(outputs_dir) / scene_id
                if dest.exists():
                    shutil.rmtree(str(dest))
                shutil.copytree(str(fsct_output_dir), str(dest))
                print(f"    FSCT outputs saved to: {dest}")

        return DetectionResult(
            detected_locations=locations,
            instance_labels=labels,
            metadata={"runtime_s": time.time() - t0, "method": "fsct"},
        )

    @property
    def name(self) -> str:
        return "fsct"


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def _import_fsct_stages(fsct_scripts: str):
    """Import FSCT stage classes from fsct_scripts/.

    Puts fsct_scripts at the front of sys.path so FSCT's modules are found
    first, then imports the four pipeline stage classes.  Modules are kept
    in sys.modules under their original bare names so Python's pickle can
    resolve class references correctly during multiprocessing.
    """
    if fsct_scripts in sys.path:
        sys.path.remove(fsct_scripts)
    sys.path.insert(0, fsct_scripts)

    try:
        from preprocessing import Preprocessing                 # noqa: PLC0415
        from inference import SemanticSegmentation              # noqa: PLC0415
        from post_segmentation_script import PostProcessing     # noqa: PLC0415
        from measure import MeasureTree                         # noqa: PLC0415
        from other_parameters import other_parameters           # noqa: PLC0415
    except ImportError as e:
        raise ImportError(
            f"Could not import FSCT modules from {fsct_scripts}: {e}\n"
            "Make sure fsct_repo is correct and all FSCT dependencies are "
            "installed (torch, torch-geometric, hdbscan, laspy, etc.)."
        ) from e

    return (
        Preprocessing, SemanticSegmentation, PostProcessing,
        MeasureTree, other_parameters,
    )


def _read_tree_locations(tree_data_csv: Path) -> np.ndarray:
    """Read x_tree_base / y_tree_base from tree_data.csv."""
    if not tree_data_csv.exists():
        return np.empty((0, 2), dtype=np.float64)
    import pandas as pd
    df = pd.read_csv(str(tree_data_csv))
    if "x_tree_base" not in df.columns or "y_tree_base" not in df.columns:
        return np.empty((0, 2), dtype=np.float64)
    x = df["x_tree_base"].to_numpy(dtype=np.float64)
    y = df["y_tree_base"].to_numpy(dtype=np.float64)
    return np.stack([x, y], axis=1)


def _read_instance_labels(segmented_las: Path) -> np.ndarray | None:
    """Read per-point tree_id from tree_aware_cropped_point_cloud.las."""
    if not segmented_las.exists():
        return None
    import laspy
    las = laspy.read(str(segmented_las))
    if hasattr(las, "tree_id"):
        return np.array(las.tree_id, dtype=np.int32)
    return None
