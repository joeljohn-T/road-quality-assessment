"""
script5B_osm_traffic.py
Tier 3 — Phase 5 Task 3
Purpose: Assign traffic_density to each Road Decay Zone from the real
         OpenStreetMap road network around the zone centroid.

Method:
    1. Query Overpass for highway ways within 500 m of each zone's real
       centroid (the Porto, Portugal coordinates where the detections were
       collected). Zones are batched into union queries of BATCH_SIZE zones
       to keep the load on the public Overpass servers low.
    2. Take the way nearest to the centroid (point-to-segment distance),
       preferring ways within 150 m, and map its highway tag to a density:
           motorway / trunk 1.0, primary 0.8, secondary 0.6, tertiary 0.4,
           residential / unclassified / living_street / service 0.2
    3. Zones with no mappable road within 500 m fall back to the earlier
       simulated assignment (Chennai road-hierarchy proportions, seed 42),
       flagged as osm_method = "fallback_simulated".

    Overpass responses are cached in cache_osm/ so reruns are offline and
    reproducible.

    india_lat / india_lon are display positions for the Chennai dashboard
    (see common.project_to_chennai); they are not used for the OSM lookup.

Inputs:  phase4B_decay_zones.csv
Outputs: phase5B_zones_with_traffic.csv
"""

import hashlib
import json
import math
import random
import time

import numpy as np
import pandas as pd
import requests

from common import (ZONES_CSV, ZONES_TRAFFIC_CSV, OSM_CACHE_DIR,
                    HIGHWAY_TO_DENSITY, project_to_chennai)

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
USER_AGENT     = "road-quality-pipeline/1.0"
SEARCH_RADII_M = (150, 500)   # nearest way within 150 m, else within 500 m
BATCH_SIZE     = 30
REQUEST_PAUSE_S = 2.0
MAX_ATTEMPTS   = 40  # public mirrors often fail fast with a transient DB error


# ── Overpass with cache ───────────────────────────────────────────────────────
def overpass(query: str) -> dict:
    OSM_CACHE_DIR.mkdir(exist_ok=True)
    cache_file = OSM_CACHE_DIR / f"{hashlib.sha1(query.encode()).hexdigest()}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    last_error = None
    for attempt in range(MAX_ATTEMPTS):
        url = OVERPASS_ENDPOINTS[attempt % len(OVERPASS_ENDPOINTS)]
        try:
            r = requests.post(url, data={"data": query},
                              headers={"User-Agent": USER_AGENT}, timeout=180)
            if r.status_code == 200:
                data = r.json()  # an overloaded/broken server can answer 200 with HTML -> ValueError, retried
                cache_file.write_text(json.dumps(data), encoding="utf-8")
                time.sleep(REQUEST_PAUSE_S)
                return data
            last_error = f"HTTP {r.status_code} from {url}"
        except (requests.RequestException, ValueError) as e:
            last_error = f"{type(e).__name__} from {url}: {e}"
        time.sleep(min(5 * 2 ** attempt, 30) + random.uniform(0, 3))  # capped exponential backoff
    raise RuntimeError(f"Overpass query failed after {MAX_ATTEMPTS} attempts: {last_error}")


# ── Geometry ──────────────────────────────────────────────────────────────────
def distance_to_way_m(lat: float, lon: float, geometry: list) -> float:
    """Shortest distance in metres from (lat, lon) to a polyline (local equirectangular)."""
    k_lat = 111_320.0
    k_lon = 111_320.0 * math.cos(math.radians(lat))
    pts = [((p["lon"] - lon) * k_lon, (p["lat"] - lat) * k_lat) for p in geometry]
    if len(pts) == 1:
        return math.hypot(*pts[0])
    best = math.inf
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        dx, dy = x2 - x1, y2 - y1
        seg2 = dx * dx + dy * dy
        t = 0.0 if seg2 == 0 else max(0.0, min(1.0, -(x1 * dx + y1 * dy) / seg2))
        best = min(best, math.hypot(x1 + t * dx, y1 + t * dy))
    return best


def fetch_ways(zones: pd.DataFrame) -> list:
    """All mappable highway ways within the largest search radius of any zone."""
    radius = max(SEARCH_RADII_M)
    ways = {}
    for start in range(0, len(zones), BATCH_SIZE):
        chunk = zones.iloc[start:start + BATCH_SIZE]
        clauses = "".join(f"way(around:{radius},{lat:.6f},{lon:.6f})[highway];"
                          for lat, lon in zip(chunk["centroid_lat"], chunk["centroid_lon"]))
        query = f"[out:json][timeout:180];({clauses});out tags geom;"
        for w in overpass(query).get("elements", []):
            if w.get("tags", {}).get("highway") in HIGHWAY_TO_DENSITY and w.get("geometry"):
                ways[w["id"]] = w
        print(f"  zones {start + 1}-{start + len(chunk)}: {len(ways)} road ways so far")
    return list(ways.values())


def nearest_road(lat: float, lon: float, ways: list):
    """Return (highway_tag, distance_m) of the nearest mappable road, or (None, None)."""
    # cheap bounding-box prefilter (~600 m) before exact distances
    dlat = 600 / 111_320.0
    dlon = 600 / (111_320.0 * math.cos(math.radians(lat)))
    near = []
    for w in ways:
        b = w.get("bounds")
        if b and (b["minlat"] > lat + dlat or b["maxlat"] < lat - dlat or
                  b["minlon"] > lon + dlon or b["maxlon"] < lon - dlon):
            continue
        near.append((distance_to_way_m(lat, lon, w["geometry"]), w["tags"]["highway"]))
    for radius in SEARCH_RADII_M:
        within = [c for c in near if c[0] <= radius]
        if within:
            d, tag = min(within)
            return tag, round(d, 1)
    return None, None


# ── Fallback: previous simulated assignment ───────────────────────────────────
def simulated_road_types(df: pd.DataFrame) -> np.ndarray:
    """Chennai OSM hierarchy proportions, seed 42, biased to busier roads for
    high-detection zones. Used only where no real road is found."""
    rng = np.random.RandomState(42)
    road_types = rng.choice(
        ["residential", "tertiary", "secondary", "primary", "trunk"],
        size=len(df), p=[0.50, 0.25, 0.15, 0.08, 0.02],
    )
    detection_rank = df["detection_count"].rank(pct=True).to_numpy()
    for i in range(len(df)):
        if detection_rank[i] > 0.85 and road_types[i] == "residential":
            road_types[i] = "secondary"
        elif detection_rank[i] > 0.95 and road_types[i] in ("residential", "tertiary"):
            road_types[i] = "primary"
    return road_types


if __name__ == "__main__":
    df = pd.read_csv(ZONES_CSV)
    print(f"Loaded {len(df)} zones from {ZONES_CSV.name}")

    df = project_to_chennai(df)
    simulated = simulated_road_types(df)

    print("Fetching OSM road network around zone centroids...")
    ways = fetch_ways(df)

    tags, dists, methods = [], [], []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        tag, dist = nearest_road(row.centroid_lat, row.centroid_lon, ways)
        if tag is None:
            tag, method = simulated[i - 1], "fallback_simulated"
        else:
            method = "osm_nearest_way"
        tags.append(tag)
        dists.append(dist)
        methods.append(method)

    df["highway_tag"]     = tags
    df["traffic_density"] = [HIGHWAY_TO_DENSITY[t] for t in tags]
    df["osm_method"]      = methods
    df["osm_distance_m"]  = dists

    print("\nLookup method:")
    print(df["osm_method"].value_counts().to_string())
    print("\nRoad type distribution:")
    print(df["highway_tag"].value_counts().to_string())
    print("\nTraffic density distribution:")
    print(df["traffic_density"].value_counts().sort_index(ascending=False).to_string())
    print(f"\nMedian distance centroid -> nearest road: {df['osm_distance_m'].median():.1f} m")

    df.to_csv(ZONES_TRAFFIC_CSV, index=False)
    print(f"\n✅ Saved: {ZONES_TRAFFIC_CSV.name}")
    print("   Columns added: india_lat, india_lon, highway_tag, traffic_density, osm_method, osm_distance_m")
    print("   Ready for script5A_ahp.py")
