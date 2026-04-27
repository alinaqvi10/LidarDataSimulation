"""
Read and display tree parameter data from the TLS dataset shapefiles.
Dataset: https://zenodo.org/records/18847411
Contains tree heights, DBH, and positions for 25 forest plots (La Palma, Canary Islands).
"""

import sys
import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
import numpy as np


def load_shapefile(path: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    return gdf


def print_summary(gdf: gpd.GeoDataFrame, path: str) -> None:
    print(f"\n{'='*60}")
    print(f"File: {path}")
    print(f"CRS: {gdf.crs}")
    print(f"Trees: {len(gdf)}")
    print(f"Columns: {list(gdf.columns)}")
    print(f"{'='*60}")

    # Show all rows, or head if large
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", "{:.3f}".format)

    print("\n--- All records ---")
    df = gdf.drop(columns="geometry").copy()
    df["x"] = gdf.geometry.x
    df["y"] = gdf.geometry.y
    print(df.to_string(index=True))

    # Statistics for numeric columns (useful for comparison)
    numeric_cols = gdf.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        print("\n--- Statistics ---")
        stats = gdf[numeric_cols].describe().T
        stats["cv%"] = (stats["std"] / stats["mean"] * 100).round(1)  # coefficient of variation
        print(stats.to_string())


def compare_with_estimates(gdf: gpd.GeoDataFrame, estimates_csv: str) -> None:
    """
    Compare reference values from the shapefile against your own estimated values.

    Expected CSV format (one row per tree, matched by tree ID or spatial proximity):
        tree_id, height_est, dbh_est

    Adapt column names below to match your actual CSV.
    """
    est = pd.read_csv(estimates_csv)
    print(f"\n{'='*60}")
    print(f"Loaded estimates: {len(est)} rows from {estimates_csv}")
    print(f"Estimate columns: {list(est.columns)}")

    # --- adapt these to your actual column names ---
    ref_height_col = next((c for c in gdf.columns if "height" in c.lower() or "ht" in c.lower()), None)
    ref_dbh_col    = next((c for c in gdf.columns if "dbh" in c.lower()), None)
    est_height_col = next((c for c in est.columns if "height" in c.lower() or "ht" in c.lower()), None)
    est_dbh_col    = next((c for c in est.columns if "dbh" in c.lower()), None)

    ref = gdf.drop(columns="geometry").reset_index(drop=True)
    merged = pd.concat([ref, est.reset_index(drop=True)], axis=1)

    if ref_height_col and est_height_col:
        err = merged[est_height_col] - merged[ref_height_col]
        rmse = np.sqrt((err**2).mean())
        mae  = err.abs().mean()
        bias = err.mean()
        print(f"\nHeight  — RMSE: {rmse:.3f}  MAE: {mae:.3f}  Bias: {bias:.3f}")

    if ref_dbh_col and est_dbh_col:
        err = merged[est_dbh_col] - merged[ref_dbh_col]
        rmse = np.sqrt((err**2).mean())
        mae  = err.abs().mean()
        bias = err.mean()
        print(f"DBH     — RMSE: {rmse:.3f}  MAE: {mae:.3f}  Bias: {bias:.3f}")

    print("\n--- Per-tree comparison ---")
    print(merged.to_string(index=True))


def main():
    parser = argparse.ArgumentParser(
        description="Read and inspect tree-parameter shapefiles from the TLS La Palma dataset."
    )
    parser.add_argument("shp", help="Path to the .shp file (or glob pattern like 'data/*.shp')")
    parser.add_argument(
        "--compare", metavar="CSV",
        help="Optional CSV with your estimated tree parameters for comparison"
    )
    args = parser.parse_args()

    shp_paths = sorted(Path(".").glob(args.shp)) if "*" in args.shp else [Path(args.shp)]
    if not shp_paths:
        print(f"No files matched: {args.shp}", file=sys.stderr)
        sys.exit(1)

    for shp_path in shp_paths:
        gdf = load_shapefile(str(shp_path))
        print_summary(gdf, str(shp_path))

        if args.compare:
            compare_with_estimates(gdf, args.compare)


if __name__ == "__main__":
    main()


'''
In the Treesegmentation directory in the current folder, I want to build a  
  pipeline which compares different tools, models, approaches for tree        
  segmentation and given the dataset point clouds and the ground truth,       
  computes and stores the detection metrics (detection rate, precision,       
  recall, f1) as well as segmentation metrics (IoU, Comission, Omission rate, 
   etc) if the dataset supports it. Make the top level pipeline first using   
  which i can select any dataset (like the one i have currently or the ones i 
   add in future for testing tree segmentation), any appraoch (3dfin, or any  
  other appraoch i add later on) and computes the metrices for tree           
  segmentation so that I can compare it

  claude --resume 8c7e5e07-b306-4dbc-a4fc-abf80fb18a9c 
'''