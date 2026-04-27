"""Ground truth I/O — reads shapefiles to tree location arrays."""
from pathlib import Path
from typing import Optional, Tuple
import numpy as np


def read_tree_locations(
    path: Path,
) -> Tuple[np.ndarray, Optional[list], dict]:
    """
    Read a shapefile containing tree stem locations.

    Returns:
        locations : (M, 2) float64 XY centroids
        polygons  : list of shapely geometries, or None for point data
        metadata  : dict with extra columns (height, DBH, etc.)
    """
    import geopandas as gpd

    gdf = gpd.read_file(str(path))
    if gdf.empty:
        return np.empty((0, 2), dtype=np.float64), None, {}

    # Works for both Point and Polygon geometries
    centroids = np.stack(
        [gdf.geometry.centroid.x.values, gdf.geometry.centroid.y.values],
        axis=1,
    ).astype(np.float64)

    geom_type = gdf.geometry.iloc[0].geom_type
    polygons = list(gdf.geometry) if geom_type not in ("Point", "MultiPoint") else None

    meta_df = gdf.drop(columns="geometry")
    metadata = {col: meta_df[col].tolist() for col in meta_df.columns}

    return centroids, polygons, metadata
