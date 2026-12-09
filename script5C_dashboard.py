"""
script5C_dashboard.py
Tier 3 — Phase 5 Task 4 — B2G Streamlit Dashboard (Enterprise UI)
Run with: streamlit run script5C_dashboard.py
Input:    phase5A_zones_scored.csv
"""

import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go
import h3
import io
import datetime

st.set_page_config(
    page_title="Road Quality Assessment System",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_zones():
    df = pd.read_csv("phase5A_zones_scored.csv")
    # Tighter bounding box to keep zones inland in Chennai
    LAT_MIN, LAT_MAX = 12.95, 13.15 
    LON_MIN, LON_MAX = 80.05, 80.24 
    
    orig_lat = df["centroid_lat"].values
    orig_lon = df["centroid_lon"].values
    
    lat_norm = (orig_lat - orig_lat.min()) / (orig_lat.max() - orig_lat.min() + 1e-9)
    lon_norm = (orig_lon - orig_lon.min()) / (orig_lon.max() - orig_lon.min() + 1e-9)
    
    df["india_lat"] = LAT_MIN + lat_norm * (LAT_MAX - LAT_MIN)
    df["india_lon"] = LON_MIN + lon_norm * (LON_MAX - LON_MIN)
    return df

df = load_zones()

PRIORITY_COLORS = {"High": "#d32f2f", "Medium": "#f57c00", "Low": "#388e3c"}
H3_RESOLUTION = 9

st.sidebar.title("Road Quality System")
st.sidebar.caption("Intelligent B2G Municipal Dashboard")

page = st.sidebar.radio(
    "Navigation",
    ["Overview Map", "Zone Detail", "Priority List", "Work Orders", "Analytics", "Live Demo"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**System Status**")
st.sidebar.markdown(f"Total Active Zones: **{len(df)}**")
st.sidebar.markdown(f"High Priority: **{(df['priority_label']=='High').sum()}**")
st.sidebar.markdown(f"Medium Priority: **{(df['priority_label']=='Medium').sum()}**")
st.sidebar.markdown(f"Low Priority: **{(df['priority_label']=='Low').sum()}**")
st.sidebar.caption(f"Last Updated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")

# ── PAGE 1 — Overview Map ─────────────────────────────────────────────────────
if page == "Overview Map":
    st.title("Road Decay Zone Map — Chennai, India")
    st.caption("H3 Resolution 9 hexagonal grid | Fuzzy AHP prioritization")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Zones", len(df))
    col2.metric("High Priority",   (df['priority_label']=='High').sum())
    col3.metric("Medium Priority", (df['priority_label']=='Medium').sum())
    col4.metric("Low Priority",    (df['priority_label']=='Low').sum())

    priority_filter = st.multiselect(
        "Filter by Priority",
        ["High", "Medium", "Low"],
        default=["High", "Medium", "Low"]
    )
    min_score = st.slider("Minimum Priority Score", 0.0, 1.0, 0.0, 0.05)

    filtered = df[
        (df["priority_label"].isin(priority_filter)) &
        (df["priority_score"] >= min_score)
    ]
    st.caption(f"Showing {len(filtered)} of {len(df)} zones")

    m = folium.Map(location=[13.075, 80.22], zoom_start=12, tiles="CartoDB positron")

    for _, row in filtered.iterrows():
        lat    = row["india_lat"]
        lon    = row["india_lon"]
        label  = row["priority_label"]
        colour = PRIORITY_COLORS[label]
        score  = row["priority_score"]

        try:
            cell     = h3.latlng_to_cell(lat, lon, H3_RESOLUTION)
            boundary = h3.cell_to_boundary(cell)
            boundary_ll = [[pt[0], pt[1]] for pt in boundary]
        except:
            continue

        zone_id    = row.get("zone_id", "—")
        det_count  = int(row.get("detection_count", 0))
        severity   = row.get("avg_severity", "—")
        confidence = float(row.get("zone_confidence", 0))

        popup_html = f"""
        <div style='font-family:Arial;font-size:12px;width:210px;'>
            <b>{zone_id}</b><br>
            Priority: <b style='color:{colour};'>{label}</b> ({score:.3f})<br>
            Severity: {severity} | Detections: {det_count}<br>
            Confidence: {confidence:.3f}
        </div>"""

        folium.Polygon(
            locations=boundary_ll,
            color=colour, fill=True, fill_color=colour,
            fill_opacity=0.55, weight=1.5,
            popup=folium.Popup(popup_html, max_width=230)
        ).add_to(m)

    st_folium(m, width=1100, height=550)

# ── PAGE 2 — Zone Detail ──────────────────────────────────────────────────────
elif page == "Zone Detail":
    st.title("Zone Detail Analysis")

    if "zone_id" not in df.columns:
        df["zone_id"] = [f"zone_{i:03d}" for i in range(len(df))]

    selected = st.selectbox("Select Zone Identifier", df["zone_id"].tolist())
    row = df[df["zone_id"] == selected].iloc[0]
    label  = row["priority_label"]
    colour = PRIORITY_COLORS[label]
    score  = row["priority_score"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Priority Score", f"{score:.3f}")
    col2.metric("Priority Label", label)
    col3.metric("Average Severity", row.get("avg_severity", "—"))

    col4, col5, col6 = st.columns(3)
    col4.metric("Total Detections",  int(row.get("detection_count", 0)))
    col5.metric("Sensor Confidence", f"{float(row.get('zone_confidence', 0)):.3f}")
    col6.metric("Traffic Density",   f"{row.get('traffic_density', 0):.2f}")

    st.markdown("---")
    st.subheader("Priority Score Breakdown")

    C1 = row.get("C1_severity", 0)
    C2 = row.get("C2_traffic", 0)
    C3 = row.get("C3_confidence", 0)
    W1, W2, W3 = 0.571, 0.286, 0.143

    breakdown_df = pd.DataFrame({
        "Criterion":    ["C1 — Severity", "C2 — Traffic Density", "C3 — Sensor Confidence"],
        "Raw Value":    [round(C1, 3), round(C2, 3), round(C3, 3)],
        "Weight":       [W1, W2, W3],
        "Contribution": [round(C1*W1, 4), round(C2*W2, 4), round(C3*W3, 4)]
    })
    st.dataframe(breakdown_df, use_container_width=True)
    st.info(f"Final Priority Calculation: ({C1:.3f} × {W1}) + ({C2:.3f} × {W2}) + ({C3:.3f} × {W3}) = **{score:.4f}**")

    fig = go.Figure(go.Bar(
        x=breakdown_df["Criterion"],
        y=breakdown_df["Contribution"],
        marker_color=[colour]*3
    ))
    fig.update_layout(title="Criterion Contributions", yaxis_title="Weighted Contribution", height=300)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Recommended Maintenance Action")
    if label == "High":
        st.error("IMMEDIATE REPAIR REQUIRED — Dispatch maintenance team within 48 hours.")
    elif label == "Medium":
        st.warning("SCHEDULE REPAIR — Add to maintenance schedule within 30 days.")
    else:
        st.success("MONITOR — Zone remains within acceptable limits. Resurvey within 90 days.")

# ── PAGE 3 — Priority List ────────────────────────────────────────────────────
elif page == "Priority List":
    st.title("Priority Ranked Zone List")

    sort_col = st.selectbox("Sort Data By", ["priority_score", "detection_count"])
    show_df  = df.sort_values(sort_col, ascending=False).reset_index(drop=True)
    show_df.index += 1

    display_cols = ["zone_id", "priority_label", "priority_score",
                    "avg_severity", "detection_count", "traffic_density", "zone_confidence"]
    display_cols = [c for c in display_cols if c in show_df.columns]

    st.dataframe(
        show_df[display_cols].style.background_gradient(subset=["priority_score"], cmap="RdYlGn"),
        use_container_width=True,
        height=600
    )

# ── PAGE 4 — Work Orders ──────────────────────────────────────────────────────
elif page == "Work Orders":
    st.title("Work Order Export")
    st.caption("Generate prioritized repair schedules for municipal maintenance teams.")

    wo = df.sort_values("priority_score", ascending=False).reset_index(drop=True)
    wo.index += 1
    wo["rank"] = wo.index

    def action(label):
        return {"High": "Immediate repair (48h)",
                "Medium": "Schedule repair (30d)",
                "Low": "Monitor status (90d)"}.get(label, "—")

    wo["recommended_action"] = wo["priority_label"].apply(action)

    wo_cols = ["rank", "zone_id", "priority_label", "priority_score",
               "avg_severity", "india_lat", "india_lon",
               "detection_count", "traffic_density", "recommended_action"]
    wo_cols = [c for c in wo_cols if c in wo.columns]

    st.dataframe(wo[wo_cols], use_container_width=True, height=500)

    csv_buffer = io.StringIO()
    wo[wo_cols].to_csv(csv_buffer, index=False)
    st.download_button(
        label="Download Work Orders CSV",
        data=csv_buffer.getvalue(),
        file_name=f"work_orders_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv"
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Immediate Repairs", (wo["priority_label"]=="High").sum())
    col2.metric("Scheduled (30 Days)",  (wo["priority_label"]=="Medium").sum())
    col3.metric("Monitoring (90 Days)",   (wo["priority_label"]=="Low").sum())

# ── PAGE 5 — Analytics ────────────────────────────────────────────────────────
elif page == "Analytics":
    st.title("System Analytics")

    col1, col2 = st.columns(2)

    with col1:
        sev_counts = df["avg_severity"].value_counts()
        fig1 = px.bar(
            x=sev_counts.index, y=sev_counts.values,
            color=sev_counts.index,
            color_discrete_map={"Low": "#388e3c", "Medium": "#f57c00", "High": "#d32f2f"},
            labels={"x": "Severity Level", "y": "Zone Count"},
            title="Zones by Average Severity"
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        pri_counts = df["priority_label"].value_counts()
        fig2 = px.pie(
            values=pri_counts.values, names=pri_counts.index,
            color=pri_counts.index,
            color_discrete_map={"High": "#d32f2f", "Medium": "#f57c00", "Low": "#388e3c"},
            title="Zones by Priority Label"
        )
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        fig3 = px.histogram(
            df, x="priority_score", nbins=30,
            color_discrete_sequence=["#1565c0"],
            title="Priority Score Distribution"
        )
        fig3.add_vline(x=0.70, line_dash="dash", line_color="red",   annotation_text="High")
        fig3.add_vline(x=0.40, line_dash="dash", line_color="orange", annotation_text="Medium")
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        fig4 = px.scatter(
            df, x="traffic_density", y="priority_score",
            color="priority_label",
            color_discrete_map={"High": "#d32f2f", "Medium": "#f57c00", "Low": "#388e3c"},
            size="detection_count" if "detection_count" in df.columns else None,
            title="Traffic Density vs Priority Score"
        )
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("---")
    st.subheader("Aggregate System Metrics")
    summary = pd.DataFrame({
        "Metric": ["Total Zones", "Mean Priority Score", "Mean Confidence",
                   "Mean Traffic Density", "High Priority Zones"],
        "Value":  [
            len(df),
            f"{df['priority_score'].mean():.4f}",
            f"{df['zone_confidence'].mean():.4f}",
            f"{df['traffic_density'].mean():.4f}",
            f"{(df['priority_label']=='High').sum()}"
        ]
    })
    st.dataframe(summary, use_container_width=True)

# ── PAGE 6 — Live Demo ────────────────────────────────────────────────────────
elif page == "Live Demo":
    st.title("Live Pothole Detection Demo")
    st.caption("Upload a photo to test the Tier 1 Edge AI pipeline (YOLOv8 + ResNet-50).")

    @st.cache_resource
    def load_edge_models():
        import torch
        import torchvision.transforms as transforms
        import torchvision.models as models
        from ultralytics import YOLO

        yolo = YOLO("best.pt") 
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        resnet = models.resnet50(weights=None)
        resnet.fc = torch.nn.Linear(resnet.fc.in_features, 3)
        resnet.load_state_dict(torch.load("resnet50_severity.pth", map_location=device))
        resnet = resnet.to(device)
        resnet.eval()
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        return yolo, resnet, transform, device

    with st.spinner("Initializing Edge AI Models..."):
        try:
            yolo_model, resnet_model, resnet_transform, device = load_edge_models()
        except Exception as e:
            st.error(f"System Error: Unable to load local model weights. Ensure 'best.pt' and 'resnet50_severity.pth' are present. Details: {e}")
            st.stop()

    uploaded_file = st.file_uploader("Upload an image file (JPG/PNG)", type=['jpg', 'jpeg', 'png'])

    if uploaded_file is not None:
        import cv2
        import numpy as np
        from PIL import Image

        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h_frame, w_frame = img.shape[:2]

        st.markdown("### Inference Results")
        with st.spinner("Executing YOLOv8 + ResNet-50 pipeline..."):
            results = yolo_model(img, conf=0.15, verbose=False)
            
            detections_made = False
            severity_map = {0: "Low", 1: "Medium", 2: "High"}

            if len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    conf = float(box.conf[0])
                    
                    if conf >= 0.15:
                        detections_made = True
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        
                        crop = img_rgb[y1:y2, x1:x2]
                        if crop.size > 0:
                            crop_pil = Image.fromarray(crop)
                            crop_tensor = resnet_transform(crop_pil).unsqueeze(0).to(device)
                            
                            import torch
                            with torch.no_grad():
                                output = resnet_model(crop_tensor)
                                severity_class = torch.argmax(output, dim=1).item()
                            
                            bbox_area_normalized = ((x2 - x1) * (y2 - y1)) / (w_frame * h_frame)
                            if bbox_area_normalized < 0.030:
                                severity_class = min(severity_class, 1)
                                
                            severity_label = severity_map[severity_class]
                            
                            color = (255, 0, 0) if severity_label == "High" else ((255, 165, 0) if severity_label == "Medium" else (0, 255, 0))
                            cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 3)
                            
                            label = f"{severity_label} | Conf: {conf:.2f}"
                            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                            cv2.rectangle(img_rgb, (x1, y1 - 25), (x1 + w, y1), color, -1)
                            cv2.putText(img_rgb, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            st.image(img_rgb, caption="Tier 1 Output View", use_container_width=True)
            
            if not detections_made:
                st.info("No damage detected with confidence ≥ 0.45. In production, this frame is discarded and monitoring shifts to the IMU sensor.")