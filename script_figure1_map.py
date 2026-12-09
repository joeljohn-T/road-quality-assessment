"""
script_figure1_map.py
Figure 1 — H3 Road Decay Zones (Chennai, simulated projection)

Exports the dashboard's Overview map, with all zones, as a standalone HTML file.
Input:  phase5A_zones_scored.csv
Output: figure1_h3_decay_zones_india.html
"""

import folium
import pandas as pd

from common import ZONES_SCORED_CSV, FIGURE1_HTML, PROJECTION_NOTE, PRIORITY_COLORS, build_zone_map

df = pd.read_csv(ZONES_SCORED_CSV)
m, skipped = build_zone_map(df)

counts = df["priority_label"].value_counts()
legend = "".join(
    f"<span style='color:{PRIORITY_COLORS[k]};'>&#11043;</span> {k} ({counts.get(k, 0)})&nbsp;&nbsp;"
    for k in ("High", "Medium", "Low")
)
title_html = f"""
<div style="position:fixed;top:10px;left:50px;z-index:9999;background:white;padding:8px 12px;
            border-radius:4px;box-shadow:0 1px 4px rgba(0,0,0,.3);font-family:Arial;font-size:13px;max-width:520px;">
  <b>Figure 1 — Road Decay Zones (H3 res 9), AHP priority</b><br>{legend}<br>
  <span style="font-size:11px;color:#555;">{PROJECTION_NOTE}</span>
</div>"""
m.get_root().html.add_child(folium.Element(title_html))
m.save(str(FIGURE1_HTML))

print(f"Drew {len(df) - skipped} of {len(df)} zones")
print(f"✅ Saved: {FIGURE1_HTML.name}")
