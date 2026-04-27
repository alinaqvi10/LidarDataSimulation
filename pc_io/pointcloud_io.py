"""Point cloud I/O — reads LAS/LAZ/PLY files to numpy arrays."""
from __future__ import annotations
from pathlib import Path
import numpy as np


def read_pointcloud(path: Path) -> np.ndarray:
    """
    Read a point cloud file and return an (N, 3+) float64 numpy array.
    Columns: x, y, z [, intensity]

    Note: coordinates are kept as float64 to preserve sub-centimetre precision.
    Large UTM coordinates (e.g. Y ~ 3,000,000 m) lose 25 cm precision when cast
    to float32, which breaks algorithms with voxel sizes ≤ 2 cm (e.g. 3DFin).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".las", ".laz"):
        return _read_las(path)
    elif suffix == ".ply":
        return _read_ply(path)
    else:
        raise ValueError(f"Unsupported point cloud format: {suffix}")


def _read_las(path: Path) -> np.ndarray:
    import laspy
    las = laspy.read(str(path))
    x = np.array(las.x, dtype=np.float64)
    y = np.array(las.y, dtype=np.float64)
    z = np.array(las.z, dtype=np.float64)
    pts = np.stack([x, y, z], axis=1)
    if hasattr(las, "intensity"):
        intensity = np.array(las.intensity, dtype=np.float64).reshape(-1, 1)
        pts = np.concatenate([pts, intensity], axis=1)
    return pts


def _read_ply(path: Path) -> np.ndarray:
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(str(path))
    return np.asarray(pcd.points, dtype=np.float64)


def write_las(path: Path, points: np.ndarray, offset: np.ndarray | None = None) -> None:
    """Write an (N, 3+) numpy array to a LAS file.

    Args:
        path   : output file path
        points : (N, 3+) array, XYZ in columns 0-2
        offset : (3,) array subtracted from XYZ before writing so that the
                 stored integers have full 1 mm precision even for large UTM
                 coordinates.  If None, uses the data minimum as offset.
    """
    import laspy
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    xyz = points[:, :3].astype(np.float64)
    if offset is None:
        offset = xyz.min(axis=0)

    header = laspy.LasHeader(point_format=0, version="1.4")
    header.offsets = offset
    header.scales = np.array([0.001, 0.001, 0.001])  # 1 mm precision

    las = laspy.LasData(header=header)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]
    las.write(str(path))
