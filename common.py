"""
common.py
Shared constants and helpers for the Tier 3 pipeline (4B -> 5B -> 5A) and the
Streamlit dashboard (5C). Everything that more than one script needs lives here
so the values cannot drift apart.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The scripts print ✅/❌ status marks; a Windows cp1252 console cannot encode
# them and would raise UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

BASE_DIR = Path(__file__).resolve().parent

# ── File paths ────────────────────────────────────────────────────────────────
HEX_CSV          = BASE_DIR / "phase4B_hex_with_labels.csv"
ZONES_CSV        = BASE_DIR / "phase4B_decay_zones.csv"
ZONES_TRAFFIC_CSV = BASE_DIR / "phase5B_zones_with_traffic.csv"
ZONES_SCORED_CSV = BASE_DIR / "phase5A_zones_scored.csv"
TABLE5_CSV       = BASE_DIR / "table5_sensitivity_analysis.csv"
FIGURE1_HTML     = BASE_DIR / "figure1_h3_decay_zones_india.html"
OSM_CACHE_DIR    = BASE_DIR / "cache_osm"
YOLO_WEIGHTS     = BASE_DIR / "best.pt"
RESNET_WEIGHTS   = BASE_DIR / "resnet50_severity.pth"

# ── AHP architecture constants (DO NOT CHANGE) ────────────────────────────────
W1 = 0.571  # C1 Severity
W2 = 0.286  # C2 Traffic density
W3 = 0.143  # C3 Sensor confidence

PAIRWISE = np.array([
    [1,    2,    4  ],
    [1/2,  1,    2  ],
    [1/4,  1/2,  1  ],
], dtype=float)

SAATY_RI_N3 = 0.58

SEVERITY_MAP = {
    "Low":     0.33,
    "Medium":  0.67,
    "High":    1.00,
    "Unknown": 0.33,
}

THRESH_HIGH   = 0.70
THRESH_MEDIUM = 0.40


def compute_ahp_cr(matrix):
    """Saaty principal-eigenvector approximation: (weights, lambda_max, CI, CR)."""
    n = matrix.shape[0]
    col_sums = matrix.sum(axis=0)
    norm = matrix / col_sums
    weights = norm.mean(axis=1)
    wsv = matrix @ weights
    lambda_max = np.mean(wsv / weights)
    CI = (lambda_max - n) / (n - 1)
    CR = CI / SAATY_RI_N3
    return weights, lambda_max, CI, CR


def assign_label(score: float) -> str:
    if score >= THRESH_HIGH:
        return "High"
    if score >= THRESH_MEDIUM:
        return "Medium"
    return "Low"


# ── H3 ────────────────────────────────────────────────────────────────────────
H3_RESOLUTION = 9
H3_RES9_AREA_M2 = 105_000  # average H3 res-9 cell area used for area_m2

# ── Road hierarchy -> traffic density ─────────────────────────────────────────
HIGHWAY_TO_DENSITY = {
    "motorway": 1.0, "motorway_link": 1.0,
    "trunk": 1.0,    "trunk_link": 1.0,
    "primary": 0.8,  "primary_link": 0.8,
    "secondary": 0.6, "secondary_link": 0.6,
    "tertiary": 0.4, "tertiary_link": 0.4,
    "residential": 0.2, "unclassified": 0.2, "living_street": 0.2,
    "service": 0.2, "road": 0.2,
}

# ── Porto -> Chennai display projection ───────────────────────────────────────
# The detection data was collected in Porto, Portugal. For the Chennai B2G demo
# the zone centroids are min-max projected into this inland Chennai box. The
# resulting india_lat / india_lon are display positions only, not real places.
CHENNAI_BBOX = (12.95, 13.15, 80.05, 80.24)  # lat_min, lat_max, lon_min, lon_max

PROJECTION_NOTE = (
    "Positions are a simulated projection of Porto, Portugal detections onto "
    "Chennai; they do not mark real Chennai road locations."
)


def project_to_chennai(df: pd.DataFrame,
                       lat_col: str = "centroid_lat",
                       lon_col: str = "centroid_lon") -> pd.DataFrame:
    """Add india_lat / india_lon by min-max scaling the real coordinates into CHENNAI_BBOX."""
    lat_min, lat_max, lon_min, lon_max = CHENNAI_BBOX
    lat = df[lat_col].to_numpy(dtype=float)
    lon = df[lon_col].to_numpy(dtype=float)
    lat_norm = (lat - lat.min()) / (lat.max() - lat.min() + 1e-9)
    lon_norm = (lon - lon.min()) / (lon.max() - lon.min() + 1e-9)
    df = df.copy()
    df["india_lat"] = lat_min + lat_norm * (lat_max - lat_min)
    df["india_lon"] = lon_min + lon_norm * (lon_max - lon_min)
    return df


# ── Map ───────────────────────────────────────────────────────────────────────
PRIORITY_COLORS = {"High": "#d32f2f", "Medium": "#f57c00", "Low": "#388e3c"}


def build_zone_map(df: pd.DataFrame, zoom_start: int = 12):
    """Folium map with one H3 res-9 hexagon per zone, coloured by priority.

    Returns (map, n_skipped) where n_skipped counts zones whose cell could not
    be drawn.
    """
    import folium
    import h3

    center = [df["india_lat"].mean(), df["india_lon"].mean()] if len(df) else [13.05, 80.15]
    m = folium.Map(location=center, zoom_start=zoom_start, tiles="CartoDB positron")
    skipped = 0

    for _, row in df.iterrows():
        label = row["priority_label"]
        colour = PRIORITY_COLORS[label]
        try:
            cell = h3.latlng_to_cell(row["india_lat"], row["india_lon"], H3_RESOLUTION)
            boundary = [[lat, lon] for lat, lon in h3.cell_to_boundary(cell)]
        except Exception:
            skipped += 1
            continue

        popup_html = f"""
        <div style='font-family:Arial;font-size:12px;width:210px;'>
            <b>{row.get('zone_id', '—')}</b><br>
            Priority: <b style='color:{colour};'>{label}</b> ({row['priority_score']:.3f})<br>
            Severity: {row.get('avg_severity', '—')} | Detections: {int(row.get('detection_count', 0))}<br>
            Road: {row.get('highway_tag', '—')} | Confidence: {float(row.get('zone_confidence', 0)):.3f}
        </div>"""

        folium.Polygon(
            locations=boundary,
            color=colour, fill=True, fill_color=colour,
            fill_opacity=0.55, weight=1.5,
            popup=folium.Popup(popup_html, max_width=230),
        ).add_to(m)

    return m, skipped
