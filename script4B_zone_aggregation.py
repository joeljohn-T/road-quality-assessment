"""
script4B_zone_aggregation.py
Tier 3 — Phase 4 Task B — Road Decay Zone aggregation

Purpose: Rebuild phase4B_decay_zones.csv from the clustered H3 cells in
         phase4B_hex_with_labels.csv, so the zone table is reproducible.

Note:    The clustering step that assigned cluster_label to each H3 cell is not
         part of this repository (its source is missing). This script starts
         from those labels.

Rules (each zone = one cluster_label; label -1 is noise and is dropped):
    n_hex_cells      number of H3 cells
    detection_count  sum              n_camera / n_imu  sum
    zone_confidence  detection-weighted mean (4 dp)
    centroid_lat/lon detection-weighted mean (6 dp)
    avg_severity     severity label carrying the most detections
    severity_scalar  SEVERITY_MAP[avg_severity]
    area_m2          n_hex_cells x 105 000 m² (mean H3 res-9 cell area)
    order            detection_count, descending

Reproduces the original phase4B_decay_zones.csv exactly, except centroids,
which can differ by 1e-6 degrees (~0.1 m) through float rounding.

Input:   phase4B_hex_with_labels.csv
Output:  phase4B_decay_zones.csv
"""

import pandas as pd

from common import HEX_CSV, ZONES_CSV, SEVERITY_MAP, H3_RES9_AREA_M2


def aggregate_zones(hex_df: pd.DataFrame) -> pd.DataFrame:
    cells = hex_df[hex_df["cluster_label"] != -1].copy()
    w = cells["detection_count"]
    cells["_wconf"] = cells["zone_confidence"] * w
    cells["_wlat"] = cells["centroid_lat"] * w
    cells["_wlon"] = cells["centroid_lon"] * w

    g = cells.groupby("cluster_label")
    det = g["detection_count"].sum()
    # severity label carrying the most detections in the zone
    severity = (cells.groupby(["cluster_label", "avg_severity"])["detection_count"].sum()
                .unstack(fill_value=0).idxmax(axis=1))

    zones = pd.DataFrame({
        "zone_id":         [f"zone_{label:04d}" for label in det.index],
        "cluster_label":   det.index,
        "n_hex_cells":     g.size().values,
        "detection_count": det.values,
        "avg_severity":    severity.values,
        "severity_scalar": severity.map(SEVERITY_MAP).values,
        "zone_confidence": (g["_wconf"].sum() / det).round(4).values,
        "centroid_lat":    (g["_wlat"].sum() / det).round(6).values,
        "centroid_lon":    (g["_wlon"].sum() / det).round(6).values,
        "n_camera":        g["n_camera"].sum().values,
        "n_imu":           g["n_imu"].sum().values,
        "area_m2":         g.size().values * H3_RES9_AREA_M2,
    })
    # pandas' default (quicksort) ordering reproduces the original file, ties included
    return zones.sort_values("detection_count", ascending=False).reset_index(drop=True)

if __name__ == "__main__":
    hex_df = pd.read_csv(HEX_CSV)
    zones = aggregate_zones(hex_df)
    n_noise = int((hex_df["cluster_label"] == -1).sum())
    print(f"Loaded {len(hex_df)} H3 cells ({n_noise} noise)")
    print(f"Built {len(zones)} Road Decay Zones")
    print(zones["avg_severity"].value_counts().to_string())
    zones.to_csv(ZONES_CSV, index=False)
    print(f"\n✅ Saved: {ZONES_CSV.name}")
