# Road Quality Assessment System

Road-damage detection and repair prioritization pipeline with a Streamlit B2G dashboard.

- **Tier 1 (edge AI):**
  - `best.pt`: YOLOv8 damage detector (linear crack, alligator crack, pothole).
  - `resnet50_severity.pth`: ResNet-50 severity classifier (Low/Medium/High).
- **Tier 3 (prioritization):**
  - Road Decay Zones built from an H3 resolution-9 grid.
  - Traffic density taken from the real OpenStreetMap road type at each zone.
  - Classic (crisp) AHP priority score: severity 0.571, traffic 0.286, confidence 0.143, with CR check and sensitivity analysis.

## About the data and locations

- **Where the data comes from.** The detections were collected in **Porto, Portugal**. All calculations, including the OpenStreetMap lookup, use those real coordinates.
- **What the map shows.** The dashboard presents the zones in **Chennai, India** for the B2G demo. Zone centroids are min-max projected into an inland Chennai box (`common.project_to_chennai`). The `india_lat` / `india_lon` columns are therefore **simulated display positions**, not real Chennai roads. The dashboard and Figure 1 say so on screen.
- **Traffic fallback.** `osm_method` records how each zone's traffic density was found. `osm_nearest_way` means the nearest OSM road within 150 m, or failing that 500 m. `fallback_simulated` means no road was found and the earlier simulated assignment (seed 42) was used.

## Pipeline

Run the steps in this order. Every script reads and writes files in the repository folder.

| Step | Script | Output |
|------|--------|--------|
| 4B | `script4B_zone_aggregation.py` | `phase4B_decay_zones.csv` (from `phase4B_hex_with_labels.csv`) |
| 5B | `script5B_osm_traffic.py` (needs internet the first time; responses are cached in `cache_osm/`) | `phase5B_zones_with_traffic.csv` |
| 5A | `script5A_ahp.py` | `phase5A_zones_scored.csv`, `table5_sensitivity_analysis.csv` |
| Fig. 1 | `script_figure1_map.py` | `figure1_h3_decay_zones_india.html` |
| 5C | `streamlit run script5C_dashboard.py` | dashboard |

Shared constants (AHP weights, thresholds, road-type densities, projection) live in `common.py`.

**Not included:**
- The clustering step that assigned `cluster_label` to the H3 cells.
- The YOLOv8 / ResNet-50 training code, which ran on Kaggle.

## Run

```bash
git lfs install && git lfs pull   # model weights are stored with Git LFS
pip install -r requirements.txt
streamlit run script5C_dashboard.py
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests check four things:
- 4B rebuilds the zone table.
- The AHP consistency ratio, weights, formula and labels are correct.
- The projection and traffic columns are valid.
- Every dashboard page renders.
