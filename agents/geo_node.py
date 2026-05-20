# agents/geo_node.py
"""
Handles geospatial queries: distance filtering, desert mapping, coverage gaps.
"""
import random
import folium
import folium.plugins
import pandas as pd
from geopy.distance import geodesic
from agents.state import AgentState
from data.ingest import get_table_as_pandas
import mlflow
import os
import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace

from utils.llm import get_llm


# Ghana region centroids for choropleth anchoring
GHANA_REGIONS = {
    "Greater Accra": (5.6037, -0.1870),
    "Ashanti": (6.6885, -1.6244),
    "Northern": (9.5431, -0.9056),
    "Western": (5.1098, -2.0674),
    "Eastern": (6.4541, -0.3690),
    "Central": (5.6667, -1.2833),
    "Volta": (6.5716, 0.4490),
    "Brong-Ahafo": (7.9528, -2.3423),
    "Upper East": (10.7551, -0.9536),
    "Upper West": (10.2529, -2.1234),
}

def build_desert_map(df: pd.DataFrame, specialty_filter: str = None) -> str:
    """
    Creates a Folium choropleth showing facility density by region.
    Marks 'cold spots' (regions with < 2 facilities for a given specialty).
    Returns HTML string.
    """
    print(">>> ENTER GEO NODE",flush=True)
    # Filter by specialty if provided
    if specialty_filter:
        mask = df["specialties"].fillna("").str.lower().str.contains(specialty_filter.lower())
        filtered_df = df[mask]
    else:
        filtered_df = df

    # Count facilities per region
    region_counts = (
        filtered_df.groupby("address_stateorregion")
        .size()
        .reset_index(name="facility_count")
    )

    # Base map centered on Ghana
    m = folium.Map(location=[7.9465, -1.0232], zoom_start=7, tiles="CartoDB positron")

    # Add facility markers
    for _, row in filtered_df.iterrows():
        lat = row.get("lat")
        lng = row.get("lng")
        if pd.isna(lat) or pd.isna(lng):
            continue

        popup_text = f"""
        <b>{row.get('name', 'Unknown')}</b><br>
        City: {row.get('address_city', 'N/A')}<br>
        Region: {row.get('address_stateorregion', 'N/A')}<br>
        Type: {row.get('facilitytypeid', 'N/A')}<br>
        Beds: {row.get('capacity', 'N/A')}<br>
        Doctors: {row.get('numberdoctors', 'N/A')}
        """

        folium.CircleMarker(
            location=[lat, lng],
            radius=6,
            color="#2196F3",
            fill=True,
            fill_color="#2196F3",
            fill_opacity=0.7,
            popup=folium.Popup(popup_text, max_width=250),
            tooltip=row.get("name", "Facility"),
        ).add_to(m)

    # Mark cold spots (region centroids with 0-1 facilities)
    for region, centroid in GHANA_REGIONS.items():
        count_row = region_counts[region_counts["address_stateorregion"] == region]
        count = int(count_row["facility_count"].values[0]) if not count_row.empty else 0
        if count < 2:
            folium.CircleMarker(
                location=centroid,
                radius=20,
                color="#FF5252",
                fill=True,
                fill_color="#FF5252",
                fill_opacity=0.3,
                tooltip=f"⚠️ MEDICAL DESERT: {region} — only {count} facility",
            ).add_to(m)

    # Add legend
    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000;
                background-color: white; padding: 15px; border-radius: 8px;
                border: 2px solid #ccc; font-size: 13px;">
        <b>VF Ghana Facility Map</b><br>
        🔵 Facility location<br>
        🔴 Medical desert (< 2 facilities)
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    return m._repr_html_()


def geo_node(state: AgentState) -> AgentState:
    """Generates geospatial analysis and Folium map."""
    df = get_table_as_pandas("facilities_main")

    with mlflow.start_run(run_name="geo_node", nested=True) as run:
        # Try to extract specialty keyword from query for filtering
        query_lower = state["query"].lower()
        specialty_filter = None
        for kw in ["cardiology", "surgery", "ophthalmology", "pediatric", "obstetric", "emergency"]:
            if kw in query_lower:
                specialty_filter = kw
                break

        map_html = build_desert_map(df, specialty_filter=specialty_filter)
        mlflow.log_param("specialty_filter", specialty_filter or "all")
        # Safely count mapped facilities only if the coordinates exist
        if "lat" in df.columns and "lng" in df.columns:
            mapped_count = len(df.dropna(subset=["lat", "lng"]))
        else:
            mapped_count = 0
        mlflow.log_metric("facilities_mapped", mapped_count)

        citation = {
            "node": "geo_node",
            "specialty_filter": specialty_filter,
            "mlflow_run_id": run.info.run_id,
        }

    return {
        **state,
        "geo_result": map_html,
        "map_html": map_html,
        "citations": state.get("citations", []) + [citation],
    }