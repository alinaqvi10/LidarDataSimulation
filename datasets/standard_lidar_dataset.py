"""
Standard LAS/LAZ + SHP dataset loader.

Expected directory layout (two styles supported):

Style A — flat with ground_truth subfolder (default):
  {root}/
    ├── plot01.las
    ├── plot02.las
    └── ground_truth/
        ├── plot01.shp   (same stem name as the LAS file)
        └── plot02.shp

Style B — each scene in its own subfolder:
  {root}/
    ├── plot01/
    │   ├── cloud.las
    │   └── ground_truth.shp
    └── plot02/
        ├── cloud.las
        └── ground_truth.shp

Config keys (all optional):
  pc_subdir     : sub-dir inside root for point clouds  (default: "")
  gt_subdir     : sub-dir inside root for shapefiles    (default: "ground_truth")
  pc_extensions : list of LAS/LAZ extensions            (default: [".las", ".laz"])
  gt_suffix     : shapefile extension                   (default: ".shp")
"""
from pathlib import Path
from typing import Iterator

from datasets.base_dataset import BaseDataset, Scene
from datasets.dataset_registry import register_dataset
from pc_io.pointcloud_io import read_pointcloud
from pc_io.groundtruth_io import read_tree_locations


@register_dataset("standard_lidar")
class StandardLidarDataset(BaseDataset):
    """Default LAS/LAZ + SHP loader — pairs each point cloud with its shapefile."""

    def __init__(self, root: Path, config: dict):
        super().__init__(root, config)
        self._pairs = self._discover_pairs()

    def _discover_pairs(self) -> list[tuple[Path, Path]]:
        pc_subdir  = self.config.get("pc_subdir", "")
        gt_subdir  = self.config.get("gt_subdir", "ground_truth")
        extensions = self.config.get("pc_extensions", [".las", ".laz"])
        gt_suffix  = self.config.get("gt_suffix", ".shp")

        pc_root = self.root / pc_subdir if pc_subdir else self.root
        gt_root = self.root / gt_subdir

        if not pc_root.exists():
            raise FileNotFoundError(f"Point cloud directory not found: {pc_root}")

        pairs: list[tuple[Path, Path]] = []
        for ext in extensions:
            for pc_path in sorted(pc_root.glob(f"*{ext}")):
                gt_path = gt_root / (pc_path.stem + gt_suffix)
                if gt_path.exists():
                    pairs.append((pc_path, gt_path))

        if not pairs:
            raise FileNotFoundError(
                f"No matching LAS/SHP pairs found under '{self.root}'.\n"
                f"  Searched for {extensions} in '{pc_root}'\n"
                f"  and '{gt_suffix}' files in '{gt_root}'."
            )
        return pairs

    def __iter__(self) -> Iterator[Scene]:
        for pc_path, gt_path in self._pairs:
            pc = read_pointcloud(pc_path)
            locations, polygons, gt_meta = read_tree_locations(gt_path)

            yield Scene(
                scene_id=pc_path.stem,
                pointcloud=pc,
                gt_tree_locations=locations,
                gt_tree_polygons=polygons,
                metadata={
                    "pc_path": str(pc_path),
                    "gt_path": str(gt_path),
                    **gt_meta,
                },
            )

    def __len__(self) -> int:
        return len(self._pairs)

    @property
    def name(self) -> str:
        return "standard_lidar"
