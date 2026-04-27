"""Point cloud downsampling strategies."""
from __future__ import annotations
from enum import Enum
import numpy as np


class DownsampleStrategy(str, Enum):
    NONE   = "none"
    VOXEL  = "voxel"
    RANDOM = "random"


def downsample(
    pc: np.ndarray,
    strategy: "DownsampleStrategy | str" = DownsampleStrategy.NONE,
    voxel_size: float = 0.10,
    keep_fraction: float = 0.5,
    seed: int | None = None,
) -> np.ndarray:
    """
    Downsample a point cloud.

    Args:
        pc             : (N, D) float32 array
        strategy       : none | voxel | random
        voxel_size     : grid cell size in metres  (voxel mode)
        keep_fraction  : fraction of points to keep (random mode)
        seed           : RNG seed for reproducibility
    """
    strategy = DownsampleStrategy(strategy)

    if strategy == DownsampleStrategy.NONE:
        return pc

    if strategy == DownsampleStrategy.VOXEL:
        return _voxel_downsample(pc, voxel_size)

    if strategy == DownsampleStrategy.RANDOM:
        rng = np.random.default_rng(seed)
        n = max(1, int(len(pc) * keep_fraction))
        idx = rng.choice(len(pc), n, replace=False)
        return pc[idx]

    raise ValueError(f"Unknown strategy: {strategy}")


def _voxel_downsample(pc: np.ndarray, voxel_size: float) -> np.ndarray:
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pc[:, :3].astype(np.float64))
        pcd_ds = pcd.voxel_down_sample(voxel_size)
        return np.asarray(pcd_ds.points, dtype=np.float64)
    except ImportError:
        return _voxel_downsample_numpy(pc, voxel_size)


def _voxel_downsample_numpy(pc: np.ndarray, voxel_size: float) -> np.ndarray:
    """Pure-numpy fallback: one point per voxel (first encountered)."""
    mins = pc[:, :3].min(axis=0)
    voxel_idx = np.floor((pc[:, :3] - mins) / voxel_size).astype(np.int64)
    _, unique_idx = np.unique(voxel_idx, axis=0, return_index=True)
    return pc[np.sort(unique_idx)]
