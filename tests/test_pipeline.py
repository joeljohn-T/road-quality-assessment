import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import (W1, W2, W3, PAIRWISE, SEVERITY_MAP, CHENNAI_BBOX, HIGHWAY_TO_DENSITY,
                    HEX_CSV, ZONES_CSV, ZONES_TRAFFIC_CSV, ZONES_SCORED_CSV, TABLE5_CSV,
                    assign_label, compute_ahp_cr, project_to_chennai)
from script4B_zone_aggregation import aggregate_zones


# ── 4B ────────────────────────────────────────────────────────────────────────
def test_zone_aggregation_reproduces_phase4B():
    built = aggregate_zones(pd.read_csv(HEX_CSV))
    original = pd.read_csv(ZONES_CSV)
    assert list(built.columns) == list(original.columns)
    assert built["zone_id"].tolist() == original["zone_id"].tolist()
    exact = [c for c in original.columns if c not in ("centroid_lat", "centroid_lon")]
    pd.testing.assert_frame_equal(built[exact], original[exact], check_dtype=False)
    for c in ("centroid_lat", "centroid_lon"):
        assert np.abs(built[c] - original[c]).max() <= 1.5e-6


# ── AHP ───────────────────────────────────────────────────────────────────────
def test_ahp_consistent_and_matches_architecture_weights():
    weights, _, _, cr = compute_ahp_cr(PAIRWISE)
    assert cr < 0.10
    np.testing.assert_allclose(weights, [W1, W2, W3], atol=1e-3)
    assert abs(W1 + W2 + W3 - 1.0) < 1e-9


@pytest.mark.parametrize("score,label", [
    (0.0, "Low"), (0.3999, "Low"), (0.40, "Medium"), (0.6999, "Medium"), (0.70, "High"), (1.0, "High"),
])
def test_assign_label_thresholds(score, label):
    assert assign_label(score) == label


def test_scored_zones_follow_formula():
    df = pd.read_csv(ZONES_SCORED_CSV)
    np.testing.assert_allclose(df["C1_severity"], df["avg_severity"].map(SEVERITY_MAP))
    np.testing.assert_allclose(df["C2_traffic"], df["traffic_density"])
    expected = df["C1_severity"] * W1 + df["C2_traffic"] * W2 + df["C3_confidence"] * W3
    np.testing.assert_allclose(df["priority_score"], expected)
    assert (df["priority_score"].apply(assign_label) == df["priority_label"]).all()


def test_sensitivity_all_accepted():
    t5 = pd.read_csv(TABLE5_CSV)
    assert len(t5) == 13
    assert (t5["Spearman_rho"] >= 0.90).all()


# ── Projection & traffic ──────────────────────────────────────────────────────
def test_projection_inside_chennai_bbox():
    lat_min, lat_max, lon_min, lon_max = CHENNAI_BBOX
    df = pd.read_csv(ZONES_TRAFFIC_CSV)
    for frame in (df, project_to_chennai(pd.read_csv(ZONES_CSV))):
        assert frame["india_lat"].between(lat_min, lat_max).all()
        assert frame["india_lon"].between(lon_min, lon_max).all()
    # the stored coordinates are exactly the shared projection
    reproj = project_to_chennai(df)
    np.testing.assert_allclose(df["india_lat"], reproj["india_lat"])
    np.testing.assert_allclose(df["india_lon"], reproj["india_lon"])


def test_traffic_density_values():
    df = pd.read_csv(ZONES_TRAFFIC_CSV)
    assert set(df["osm_method"]) <= {"osm_nearest_way", "fallback_simulated"}
    assert df["highway_tag"].isin(HIGHWAY_TO_DENSITY).all()
    np.testing.assert_allclose(df["traffic_density"], df["highway_tag"].map(HIGHWAY_TO_DENSITY))
    osm = df[df["osm_method"] == "osm_nearest_way"]
    assert osm["osm_distance_m"].between(0, 500).all()


# ── Dashboard smoke test ──────────────────────────────────────────────────────
PAGES = ["Overview Map", "Zone Detail", "Priority List", "Work Orders", "Analytics", "Live Demo"]


@pytest.mark.parametrize("page", PAGES)
def test_dashboard_page_renders(page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "script5C_dashboard.py"), default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
