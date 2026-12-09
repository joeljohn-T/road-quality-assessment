# Road Quality Assessment System

Road-damage detection and repair prioritization pipeline with a Streamlit B2G dashboard.

- **Tier 1 (edge AI):** YOLOv8 damage detector (`best.pt`: linear crack, alligator crack, pothole) + ResNet-50 severity classifier (`resnet50_severity.pth`: Low/Medium/High).
- **Tier 3 (prioritization):** decay zones on an H3 resolution-9 grid, traffic density from road hierarchy, AHP-weighted priority score (severity 0.571, traffic 0.286, confidence 0.143) with sensitivity analysis.

## Pipeline files

| Step | Script | Output |
|------|--------|--------|
| 4B   | *(not included)* | `phase4B_decay_zones.csv`, `phase4B_hex_with_labels.csv` |
| 5B   | `figure1_h3_decay_zones_india.html` (Python source of `script5B_osm_traffic.py`) | `phase5B_zones_with_traffic.csv` |
| 5A   | `tempCodeRunnerFile.python` (Python source of `script5A_fuzzy_ahp.py`) | `phase5A_zones_scored.csv`, `table5_sensitivity_analysis.csv` |
| 5C   | `script5C_dashboard.py` | Streamlit dashboard |

## Run

```bash
git lfs install      # model weights are stored with Git LFS
pip install -r requirements.txt
streamlit run script5C_dashboard.py
```
