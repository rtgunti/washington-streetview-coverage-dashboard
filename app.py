#!/usr/bin/env python3
"""Interactive Washington street-view coverage dashboard."""

from __future__ import annotations

import base64
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "assets"
STATEWIDE_CSV = DATA_DIR / "coverage_by_year_statewide.csv"
ROAD_CLASS_CSV = DATA_DIR / "coverage_by_year_and_road_class.csv"
CUMULATIVE_CSV = DATA_DIR / "cumulative_coverage.csv"
OVERLAP_CSV = DATA_DIR / "cumulative_overlap.csv"
CITY_COVERAGE_DB = DATA_DIR / "city_coverage.sqlite"
CITY_MAP_TEMPLATE = SCRIPT_DIR / "city_map.html"
BASEMAP_STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"
TRACKS_GPKG = DATA_DIR / "imagery_tracks_by_year.gpkg"
MAP_COVERAGE_FILES = {
    "Mapillary": DATA_DIR / "mapillary_coverage_2020_2026.fgb",
    "KartaView": DATA_DIR / "kartaview_coverage_2020_2026.fgb",
    "SRView": DATA_DIR / "srview_coverage_2020_2026.fgb",
}
WASHINGTON_BOUNDARY = DATA_DIR / "washington_state_boundary.geojson"
STATE_JSON = DATA_DIR / "statewide_analysis_state.json"
KARTAVIEW_CACHE = DATA_DIR / "kartaview_cache.sqlite"
YEARS = list(range(2020, 2027))
PROVIDER_COLORS = {
    "Mapillary": "#168f75",
    "KartaView": "#7856c8",
    "SRView": "#d97706",
}
DEFAULT_COVERAGE_RASTERS = {
    "Mapillary": "app/static/mapillary_coverage_default.png",
    "KartaView": "app/static/kartaview_coverage_default.png",
    "SRView": "app/static/srview_coverage_default.png",
}
DEFAULT_COVERAGE_COUNTS = {
    "Mapillary": 764_718,
    "KartaView": 299_710,
    "SRView": 349_072,
}
DEFAULT_RASTER_BOUNDS = [-124.95, 45.30, -116.80, 49.20]
ROAD_CLASS_ORDER = [
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "residential",
    "living_street",
    "unclassified",
    "service",
    "unknown",
]
STATEWIDE_COORDINATE_GRID_DEGREES = 0.00005
STATEWIDE_SIMPLIFY_TOLERANCE_METERS = 50.0


st.set_page_config(
    page_title="Washington imagery coverage",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
      --ink: #17231f;
      --muted: #5f6e68;
      --paper: #f7f7f2;
      --line: #d9dfda;
      --mapillary: #168f75;
      --kartaview: #7856c8;
    }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stSidebar"] { background: #edf1ec; }
    [data-testid="stMetric"] {
      background: #ffffff;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 0.85rem 1rem;
      box-shadow: 0 2px 8px rgba(30, 45, 38, 0.04);
    }
    .coverage-kicker {
      color: var(--muted);
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.11em;
      text-transform: uppercase;
      margin-bottom: 0.25rem;
    }
    .coverage-title {
      font-family: Georgia, 'Times New Roman', serif;
      font-size: clamp(2rem, 4vw, 3.35rem);
      font-weight: 500;
      line-height: 1.02;
      letter-spacing: -0.045em;
      margin: 0 0 0.55rem 0;
    }
    .coverage-subtitle {
      color: var(--muted);
      font-size: 1.05rem;
      max-width: 62rem;
      line-height: 1.55;
      margin-bottom: 0.8rem;
    }
    .status-chip {
      display: inline-block;
      border: 1px solid var(--line);
      border-radius: 99px;
      background: #fff;
      padding: 0.28rem 0.65rem;
      color: var(--muted);
      font-size: 0.78rem;
      font-weight: 650;
      margin: 0 0.35rem 0.35rem 0;
    }
    .provider-dot {
      display: inline-block;
      width: 0.58rem;
      height: 0.58rem;
      border-radius: 50%;
      margin-right: 0.35rem;
    }
    .map-legend {
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem 1.15rem;
      align-items: center;
      margin: -0.2rem 0 0.65rem;
      color: var(--muted);
      font-size: 0.86rem;
    }
    .map-legend-item { display: inline-flex; align-items: center; gap: 0.4rem; }
    .map-legend-line { width: 1.7rem; border-top: 4px solid; border-radius: 2px; }
    .section-rule { border-top: 1px solid var(--line); margin: 1.8rem 0 1rem; }
    .method-note {
      background: #eef2ed;
      border-left: 4px solid #91a399;
      padding: 0.85rem 1rem;
      color: #46554f;
      font-size: 0.9rem;
      line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def file_version(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


@st.cache_data(show_spinner=False)
def load_csv(path: str, version: int) -> pd.DataFrame:
    del version
    frame = pd.read_csv(path)
    numeric = [
        "capture_year",
        "total_road_km",
        "covered_road_km",
        "road_km_with_any_coverage",
        "segments_with_coverage",
        "coverage_pct",
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["provider"] = frame["provider"].astype(str)
    frame["road_class"] = frame["road_class"].astype(str)
    return frame


def load_progress() -> dict:
    result = {
        "queries": {},
        "sequences": {},
        "coverage": {},
        "photos": 0,
        "phase": "not_started",
        "updated_at": None,
    }
    if KARTAVIEW_CACHE.is_file():
        uri = f"file:{KARTAVIEW_CACHE}?mode=ro"
        try:
            with sqlite3.connect(uri, uri=True, timeout=3) as con:
                for table, key in (
                    ("coverage_tiles", "coverage"),
                    ("queries", "queries"),
                    ("sequences", "sequences"),
                ):
                    result[key] = dict(
                        con.execute(
                            f"SELECT status, COUNT(*) FROM {table} GROUP BY status"
                        ).fetchall()
                    )
                result["photos"] = int(
                    con.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
                )
        except sqlite3.Error as exc:
            result["read_error"] = str(exc)
    if STATE_JSON.is_file():
        try:
            state = json.loads(STATE_JSON.read_text(encoding="utf-8"))
            result["phase"] = state.get("phase", result["phase"])
            result["updated_at"] = state.get("updated_at")
        except (OSError, json.JSONDecodeError):
            pass
    return result


def format_phase(phase: str) -> str:
    return phase.replace("_", " ").strip().title()


def parse_coordinate(value: str) -> tuple[float, float]:
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", value)
    if len(numbers) != 2:
        raise ValueError("Enter one latitude and longitude pair, such as 47.6062, -122.3321.")
    latitude, longitude = map(float, numbers)
    if not (45.3 <= latitude <= 49.2 and -125.0 <= longitude <= -116.8):
        raise ValueError(
            "The coordinate must be in or immediately around Washington and use "
            "latitude, longitude order."
        )
    return latitude, longitude


def latest_data_time() -> str:
    if not STATE_JSON.is_file():
        return "not available"
    try:
        updated_at = json.loads(STATE_JSON.read_text(encoding="utf-8")).get("updated_at")
        if not updated_at:
            return "not available"
        return datetime.fromisoformat(updated_at).astimezone().strftime("%b %d, %Y")
    except (OSError, ValueError, json.JSONDecodeError):
        return "not available"


def provider_legend(providers: list[str]) -> None:
    items = []
    for provider in providers:
        color = PROVIDER_COLORS.get(provider, "#6b756f")
        items.append(
            f'<span class="status-chip"><span class="provider-dot" '
            f'style="background:{color}"></span>{provider}</span>'
        )
    st.markdown("".join(items), unsafe_allow_html=True)


@st.fragment(run_every=30)
def live_collection_status() -> None:
    progress = load_progress()
    queries = progress["queries"]
    complete = int(queries.get("complete", 0))
    failed = int(queries.get("failed", 0))
    pending = int(queries.get("pending", 0))
    total = complete + failed + pending
    fraction = complete / total if total else 0.0

    st.markdown("#### Live KartaView collection")
    if total:
        st.progress(
            fraction,
            text=f"{complete:,} of {total:,} discovery queries complete ({fraction:.1%})",
        )
        first_row = st.columns(2)
        first_row[0].metric("Queries remaining", f"{pending:,}")
        first_row[1].metric("Photos cached", f"{progress['photos']:,}")
        second_row = st.columns(2)
        second_row[0].metric(
            "Sequences found",
            f"{sum(progress['sequences'].values()):,}",
        )
        second_row[1].metric("Retry queue", f"{failed:,}")
        if failed:
            st.caption(
                "Failed requests are retained in the resumable cache and retried "
                "by the statewide supervisor."
            )
    else:
        st.info("KartaView collection has not started or its cache is unavailable.")


def annual_chart(frame: pd.DataFrame) -> alt.Chart:
    providers = list(dict.fromkeys(frame["provider"].astype(str)))
    base = alt.Chart(frame).encode(
        x=alt.X(
            "capture_year:O",
            title="Capture year",
            axis=alt.Axis(labelAngle=0),
        ),
        color=alt.Color(
            "provider:N",
            title=None,
            scale=alt.Scale(
                domain=providers,
                range=[PROVIDER_COLORS.get(p, "#6b756f") for p in providers],
            ),
        ),
        tooltip=[
            alt.Tooltip("provider:N", title="Provider"),
            alt.Tooltip("capture_year:O", title="Year"),
            alt.Tooltip("covered_road_km:Q", title="Covered road", format=",.1f"),
            alt.Tooltip("coverage_pct:Q", title="Coverage", format=".2f"),
            alt.Tooltip(
                "segments_with_coverage:Q", title="Segments touched", format=",.0f"
            ),
        ],
    )
    lines = base.mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=3).encode(
        y=alt.Y("coverage_pct:Q", title="Road length covered (%)")
    )
    return lines.properties(height=360)


@st.cache_data(show_spinner=False)
def load_cumulative_coverage(path: str, version: int) -> pd.DataFrame:
    """Load deployment-ready cumulative coverage summaries."""
    del version
    frame = pd.read_csv(path)
    frame["cutoff_year"] = pd.to_numeric(frame["cutoff_year"]).astype(int)
    return frame


@st.cache_data(max_entries=8, show_spinner=False)
def load_cumulative_overlap(
    path: str,
    version: int,
    cutoff_year: int,
) -> pd.DataFrame:
    """Load provider overlap for one deployment-ready cutoff year."""
    del version
    frame = pd.read_csv(path)
    return frame[pd.to_numeric(frame["cutoff_year"]).eq(int(cutoff_year))].copy()


def cumulative_chart(frame: pd.DataFrame) -> alt.Chart:
    providers = list(dict.fromkeys(frame["provider"].astype(str)))
    return (
        alt.Chart(frame)
        .mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=3)
        .encode(
            x=alt.X(
                "cutoff_year:O",
                title="Coverage through year",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y(
                "touched_pct:Q",
                title="Cumulative road network touched (%)",
                scale=alt.Scale(zero=True),
            ),
            color=alt.Color(
                "provider:N",
                title=None,
                scale=alt.Scale(
                    domain=providers,
                    range=[PROVIDER_COLORS.get(p, "#6b756f") for p in providers],
                ),
            ),
            tooltip=[
                alt.Tooltip("provider:N", title="Provider"),
                alt.Tooltip("cutoff_year:O", title="Through year"),
                alt.Tooltip("touched_road_km:Q", title="Road touched (km)", format=",.0f"),
                alt.Tooltip("touched_pct:Q", title="Network touched", format=".2f"),
                alt.Tooltip("segments_touched:Q", title="Segments", format=",.0f"),
            ],
        )
        .properties(height=360)
    )


def comparison_class_chart(frame: pd.DataFrame) -> alt.Chart:
    providers = list(dict.fromkeys(frame["provider"].astype(str)))
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
        .encode(
            y=alt.Y(
                "road_class:N",
                title=None,
                sort=[x for x in ROAD_CLASS_ORDER if x in set(frame["road_class"])],
            ),
            x=alt.X(
                "touched_pct:Q",
                title="Cumulative road network touched (%)",
                scale=alt.Scale(domain=[0, 100], nice=False),
                axis=alt.Axis(values=[0, 20, 40, 60, 80, 100]),
            ),
            yOffset="provider:N",
            color=alt.Color(
                "provider:N",
                title=None,
                scale=alt.Scale(
                    domain=providers,
                    range=[PROVIDER_COLORS.get(p, "#6b756f") for p in providers],
                ),
            ),
            tooltip=[
                alt.Tooltip("provider:N", title="Provider"),
                alt.Tooltip("road_class:N", title="Road class"),
                alt.Tooltip("touched_road_km:Q", title="Road touched (km)", format=",.0f"),
                alt.Tooltip("touched_pct:Q", title="Network touched", format=".2f"),
            ],
        )
        .properties(height=360)
    )


def combined_class_chart(frame: pd.DataFrame) -> alt.LayerChart:
    road_order = [
        road_class
        for road_class in ROAD_CLASS_ORDER
        if road_class in set(frame["road_class"])
    ]
    frame = frame.copy()
    frame["coverage_label"] = frame["coverage_pct"].map(lambda value: f"{value:.1f}%")
    base = alt.Chart(frame).encode(
        y=alt.Y("road_class:N", title=None, sort=road_order),
        x=alt.X(
            "coverage_pct:Q",
            title="Road network with imagery (%)",
            scale=alt.Scale(domain=[0, 100], nice=False),
            axis=alt.Axis(values=[0, 20, 40, 60, 80, 100]),
        ),
        tooltip=[
            alt.Tooltip("road_class:N", title="Road class"),
            alt.Tooltip("covered_road_km:Q", title="Roads with imagery", format=",.0f"),
            alt.Tooltip("total_road_km:Q", title="Selected road network", format=",.0f"),
            alt.Tooltip("coverage_pct:Q", title="Coverage", format=".2f"),
        ],
    )
    bars = base.mark_bar(color="#246b57", cornerRadiusEnd=3)
    labels = base.mark_text(
        align="left",
        baseline="middle",
        dx=6,
        color="#27332e",
        fontSize=12,
    ).encode(text=alt.Text("coverage_label:N"))
    return (bars + labels).properties(height=360)


def overlap_chart(frame: pd.DataFrame) -> alt.VConcatChart:
    order = ["One source", "Two sources", "All three", "Neither"]
    colors = ["#8fc7ba", "#397c6f", "#17231f", "#c8ceca"]
    tick_step = 50_000
    total_road_km = float(frame["road_km"].sum())
    axis_max = max(tick_step, int(np.ceil(total_road_km / tick_step) * tick_step))
    tick_values = list(range(0, axis_max + tick_step, tick_step))
    shared_scale = alt.Scale(domain=[0, axis_max], nice=False)

    bars = (
        alt.Chart(frame)
        .mark_bar(size=42)
        .encode(
            x=alt.X(
                "road_km:Q",
                stack="zero",
                axis=None,
                scale=shared_scale,
            ),
            color=alt.Color(
                "availability:N",
                title=None,
                sort=order,
                scale=alt.Scale(domain=order, range=colors),
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
            order=alt.Order("order:Q"),
            tooltip=[
                alt.Tooltip("availability:N", title="Availability"),
                alt.Tooltip("road_km:Q", title="Road network", format=",.0f"),
                alt.Tooltip("share_pct:Q", title="Share", format=".2f"),
            ],
        )
        .properties(height=54)
    )
    axis = (
        alt.Chart(pd.DataFrame({"road_km": [0, axis_max]}))
        .mark_point(opacity=0)
        .encode(
            x=alt.X(
                "road_km:Q",
                scale=shared_scale,
                axis=alt.Axis(
                    values=tick_values,
                    format=",d",
                    labelColor="#27332e",
                    labelFontSize=13,
                    labelPadding=9,
                    tickColor="#75827c",
                    tickSize=7,
                    domainColor="#75827c",
                    domainWidth=1,
                    grid=False,
                    title="Road network (km)",
                    titleColor="#46554f",
                    titleFontSize=13,
                    titlePadding=16,
                ),
            )
        )
        .properties(height=1)
    )
    return alt.vconcat(bars, axis, spacing=2).resolve_scale(x="shared")


def road_class_chart(frame: pd.DataFrame) -> alt.Chart:
    providers = list(dict.fromkeys(frame["provider"].astype(str)))
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
        .encode(
            y=alt.Y(
                "road_class:N",
                title=None,
                sort=[x for x in ROAD_CLASS_ORDER if x in set(frame["road_class"])],
            ),
            x=alt.X("coverage_pct:Q", title="Road length covered (%)"),
            color=alt.Color(
                "provider:N",
                title=None,
                scale=alt.Scale(
                    domain=providers,
                    range=[PROVIDER_COLORS.get(p, "#6b756f") for p in providers],
                ),
            ),
            row=alt.Row(
                "capture_year:O",
                title=None,
                header=alt.Header(labelOrient="top", labelFontSize=14),
            ),
            tooltip=[
                alt.Tooltip("provider:N", title="Provider"),
                alt.Tooltip("capture_year:O", title="Year"),
                alt.Tooltip("road_class:N", title="Road class"),
                alt.Tooltip("covered_road_km:Q", title="Covered km", format=",.1f"),
                alt.Tooltip("total_road_km:Q", title="Road km", format=",.1f"),
                alt.Tooltip("coverage_pct:Q", title="Coverage", format=".2f"),
            ],
        )
        .properties(height=260)
        .resolve_scale(y="independent")
    )


@st.cache_data(show_spinner=False)
def load_boundary_geojson(path: str, version: int) -> dict:
    del version
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(max_entries=5, show_spinner=False)
def load_local_base_roads(
    path: str,
    version: int,
    latitude: float,
    longitude: float,
    radius_km: float,
) -> tuple[dict, dict]:
    del version
    import geopandas as gpd
    import shapely
    from pyproj import Transformer

    latitude_pad = radius_km / 110.574 * 1.15
    longitude_pad = radius_km / (111.320 * max(0.2, abs(__import__("math").cos(__import__("math").radians(latitude))))) * 1.15
    bbox = (
        longitude - longitude_pad,
        latitude - latitude_pad,
        longitude + longitude_pad,
        latitude + latitude_pad,
    )
    roads = gpd.read_file(
        path,
        layer="washington_overture_roads_qgis",
        bbox=bbox,
        engine="pyogrio",
    )
    to_analysis = Transformer.from_crs(4326, 5070, always_xy=True)
    to_wgs84 = Transformer.from_crs(5070, 4326, always_xy=True)
    center = shapely.Point(*to_analysis.transform(longitude, latitude))
    search_area = center.buffer(radius_km * 1000.0)
    if roads.empty:
        return {"type": "FeatureCollection", "features": []}, shapely.geometry.mapping(
            shapely.transform(search_area, to_wgs84.transform, interleaved=False)
        )
    roads = roads.to_crs(5070)
    roads = roads[roads.geometry.intersects(search_area)].copy()
    roads["geometry"] = roads.geometry.intersection(search_area)
    roads = roads[~roads.geometry.is_empty].to_crs(4326)
    roads["geometry"] = roads.geometry.simplify(0.000015, preserve_topology=True)
    road_geojson = json.loads(roads[["geometry"]].to_json())
    area_geojson = shapely.geometry.mapping(
        shapely.transform(search_area, to_wgs84.transform, interleaved=False)
    )
    return road_geojson, area_geojson


@st.cache_data(max_entries=12, show_spinner="Loading original imagery tracks…")
def load_local_provider_tracks(
    provider: str,
    years: tuple[int, ...],
    latitude: float,
    longitude: float,
    radius_km: float,
    combined_path: str,
    combined_version: int,
) -> tuple[dict, int]:
    del combined_version
    import geopandas as gpd
    from pyproj import Transformer
    import shapely

    latitude_pad = radius_km / 110.574 * 1.15
    longitude_pad = radius_km / (
        111.320
        * max(0.2, abs(__import__("math").cos(__import__("math").radians(latitude))))
    ) * 1.15
    bbox = (
        longitude - longitude_pad,
        latitude - latitude_pad,
        longitude + longitude_pad,
        latitude + latitude_pad,
    )
    path = Path(combined_path)
    if not path.is_file():
        return {}, 0
    frame = gpd.read_file(path, layer="imagery_tracks_by_year", bbox=bbox)
    frame = frame.loc[
        frame["provider"].astype(str).eq(provider)
        & pd.to_numeric(frame["capture_year"], errors="coerce").isin(years)
    ].copy()
    frame["imagery_type"] = "Sequence track"
    if frame.empty:
        return {}, 0
    if frame.crs is None:
        frame = frame.set_crs(4326)
    frame = frame[frame.geometry.notna() & ~frame.geometry.is_empty].to_crs(5070)
    center = shapely.Point(
        *Transformer.from_crs(4326, 5070, always_xy=True).transform(longitude, latitude)
    )
    search_area = center.buffer(radius_km * 1000.0)
    frame = frame[frame.geometry.intersects(search_area)].copy()
    if frame.empty:
        return {}, 0
    frame["geometry"] = frame.geometry.intersection(search_area)
    frame = frame[~frame.geometry.is_empty].to_crs(4326)
    frame["geometry"] = frame.geometry.simplify(0.000008, preserve_topology=True)
    frame["layer_type"] = "Original provider track"
    frame["road_class"] = ""
    frame["coverage_bucket"] = ""
    return json.loads(
        frame[
            [
                "layer_type",
                "imagery_type",
                "road_class",
                "coverage_bucket",
                "geometry",
            ]
        ].to_json()
    ), len(frame)


@st.cache_data(max_entries=12, show_spinner="Loading covered-road map…")
def load_covered_road_geojson(
    coverage_path: str,
    coverage_version: int,
    years: tuple[int, ...],
    road_classes: tuple[str, ...],
    focus: tuple[float, float, float] | None,
) -> tuple[dict[str, dict], int]:
    """Read the compact provider layer prepared for cloud deployment."""
    del coverage_version
    import geopandas as gpd
    import shapely
    from pyproj import Transformer

    bbox = None
    search_area = None
    if focus is not None:
        latitude, longitude, radius_km = focus
        to_analysis = Transformer.from_crs(4326, 5070, always_xy=True)
        center = shapely.Point(*to_analysis.transform(longitude, latitude))
        search_area = center.buffer(radius_km * 1000.0)
        bbox = search_area.bounds

    frame = gpd.read_file(coverage_path, bbox=bbox, engine="pyogrio")
    year_columns = [f"y{year}" for year in years if f"y{year}" in frame.columns]
    if not year_columns:
        return {}, 0
    year_mask = frame[year_columns].fillna(0).astype(bool).any(axis=1)
    frame = frame.loc[
        year_mask & frame["road_class"].astype(str).isin(road_classes)
    ].copy()
    if frame.empty:
        return {}, 0

    if frame.crs is None:
        frame = frame.set_crs(5070)
    if search_area is not None:
        frame = frame[frame.geometry.intersects(search_area)].copy()
        frame["geometry"] = frame.geometry.intersection(search_area)
        frame = frame[~frame.geometry.is_empty]
    if frame.empty:
        return {}, 0

    segment_count = int(pd.to_numeric(frame["segment_count"], errors="coerce").sum())
    features = []
    transformer = Transformer.from_crs(frame.crs, 4326, always_xy=True)
    for road_class in road_classes:
        geometries = frame.loc[
            frame["road_class"].astype(str).eq(road_class), "geometry"
        ].array
        if len(geometries) == 0:
            continue
        merged = shapely.line_merge(shapely.union_all(geometries))
        if focus is None:
            merged = shapely.simplify(
                merged,
                STATEWIDE_SIMPLIFY_TOLERANCE_METERS,
                preserve_topology=False,
            )
        merged = shapely.transform(merged, transformer.transform, interleaved=False)
        if focus is None:
            merged = shapely.set_precision(
                merged,
                STATEWIDE_COORDINATE_GRID_DEGREES,
                mode="valid_output",
            )
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "layer_type": "Derived covered road",
                    "road_class": road_class,
                    "coverage_bucket": "available",
                    "imagery_type": "",
                },
                "geometry": shapely.geometry.mapping(merged),
            }
        )
    if not features:
        return {}, 0
    return {"full": {"type": "FeatureCollection", "features": features}}, segment_count


def render_covered_roads_map(
    providers_to_show: list[str],
    years_to_show: list[int],
    time_label: str,
    road_classes: list[str],
    focus: tuple[float, float, float] | None,
    show_source_tracks: bool,
) -> None:
    st.subheader("Roads with imagery coverage")
    if not WASHINGTON_BOUNDARY.is_file():
        st.error("The packaged Washington boundary is missing.")
        return
    if not road_classes:
        st.info("Select at least one road class to draw the map.")
        return

    coverage_paths = {
        provider: MAP_COVERAGE_FILES[provider]
        for provider in providers_to_show
        if provider in MAP_COVERAGE_FILES and MAP_COVERAGE_FILES[provider].is_file()
    }
    available_providers = [
        provider for provider, path in coverage_paths.items() if path.is_file()
    ]
    missing_providers = [
        provider for provider in providers_to_show if provider not in available_providers
    ]
    if not available_providers:
        st.info(
            f"Coverage geometry for {time_label} is not available for the selected "
            "provider layers yet."
        )
        return
    use_fast_statewide = (
        focus is None
        and tuple(years_to_show) == tuple(YEARS)
        and set(road_classes) == set(ROAD_CLASS_ORDER)
    )

    try:
        import pydeck as pdk

        boundary = load_boundary_geojson(
            str(WASHINGTON_BOUNDARY), file_version(WASHINGTON_BOUNDARY)
        )
        bucket_style = {
            "low": (75, 1.0),
            "partial": (120, 1.4),
            "high": (165, 1.9),
            "full": (210, 2.5),
        }
        layers = [
            pdk.Layer(
                "GeoJsonLayer",
                boundary,
                stroked=True,
                filled=True,
                get_fill_color=[247, 247, 242, 12],
                get_line_color=[36, 49, 43, 230],
                get_line_width=2.2,
                line_width_min_pixels=1.8,
                pickable=False,
            )
        ]
        if focus is not None:
            latitude, longitude, radius_km = focus

        segment_counts: dict[str, int] = {}
        track_counts: dict[str, int] = {}
        for provider in available_providers:
            track_counts[provider] = 0
            if use_fast_statewide:
                segment_counts[provider] = DEFAULT_COVERAGE_COUNTS[provider]
                layers.append(
                    pdk.Layer(
                        "BitmapLayer",
                        image=f"'{DEFAULT_COVERAGE_RASTERS[provider]}'",
                        bounds=DEFAULT_RASTER_BOUNDS,
                        opacity=1.0,
                        pickable=False,
                    )
                )
                continue
            coverage_layers, segment_counts[provider] = load_covered_road_geojson(
                str(coverage_paths[provider]),
                file_version(coverage_paths[provider]),
                tuple(years_to_show),
                tuple(road_classes),
                focus,
            )
            color_hex = PROVIDER_COLORS.get(provider, "#56635d").lstrip("#")
            rgb = [int(color_hex[i : i + 2], 16) for i in (0, 2, 4)]
            for bucket in ("low", "partial", "high", "full"):
                if bucket not in coverage_layers:
                    continue
                for feature in coverage_layers[bucket]["features"]:
                    feature["properties"]["provider"] = provider
                alpha, width = bucket_style[bucket]
                layers.append(
                    pdk.Layer(
                        "GeoJsonLayer",
                        coverage_layers[bucket],
                        stroked=True,
                        filled=False,
                        get_line_color=rgb + [alpha],
                        get_line_width=width,
                        line_width_min_pixels=1.2,
                        pickable=True,
                    )
                )

            if focus is not None and show_source_tracks:
                source_tracks, track_counts[provider] = load_local_provider_tracks(
                    provider,
                    tuple(years_to_show),
                    latitude,
                    longitude,
                    radius_km,
                    str(TRACKS_GPKG),
                    file_version(TRACKS_GPKG),
                )
                if source_tracks:
                    for feature in source_tracks["features"]:
                        feature["properties"]["provider"] = provider
                    layers.append(
                        pdk.Layer(
                            "GeoJsonLayer",
                            source_tracks,
                            stroked=True,
                            filled=False,
                            get_line_color=rgb + [255],
                            get_line_width=1.15,
                            line_width_min_pixels=1.7,
                            pickable=True,
                        )
                    )

        if focus is not None:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    [
                        {
                            "position": [longitude, latitude],
                            "provider": "",
                            "layer_type": "Searched coordinate",
                            "imagery_type": "",
                            "road_class": "",
                            "coverage_bucket": "",
                        }
                    ],
                    get_position="position",
                    get_fill_color=[255, 255, 255, 255],
                    get_line_color=[24, 31, 28, 255],
                    get_radius=12,
                    radius_min_pixels=5,
                    radius_max_pixels=8,
                    stroked=True,
                    line_width_min_pixels=2,
                    pickable=True,
                )
            )
            zoom_by_radius = {
                1.0: 13.0,
                2.0: 12.0,
                5.0: 10.7,
                10.0: 9.7,
                20.0: 8.7,
            }
            view = pdk.ViewState(
                latitude=latitude,
                longitude=longitude,
                zoom=zoom_by_radius.get(float(radius_km), 10.7),
            )
        else:
            view = pdk.ViewState(latitude=47.27, longitude=-120.86, zoom=6.0)

        deck = pdk.Deck(
            layers=layers,
            initial_view_state=view,
            map_style=BASEMAP_STYLE,
            tooltip={
                "text": "{provider}\n{layer_type}\n"
                "{imagery_type}{road_class}\n{coverage_bucket}"
            },
        )
        provider_key = "-".join(available_providers)
        years_key = "-".join(str(year) for year in years_to_show)
        classes_key = "-".join(road_classes)
        legend_items = []
        for provider in available_providers:
            legend_items.append(
                '<span class="map-legend-item"><span class="map-legend-line" '
                f'style="border-color:{PROVIDER_COLORS.get(provider, "#56635d")}"></span>'
                f'{provider} coverage</span>'
            )
        st.markdown(
            '<div class="map-legend">' + "".join(legend_items) + "</div>",
            unsafe_allow_html=True,
        )
        st.pydeck_chart(
            deck,
            use_container_width=True,
            height=560,
            key=(
                f"covered-road-map-v6-{provider_key}-{years_key}-{classes_key}-"
                f"{focus if focus is not None else 'statewide'}-{show_source_tracks}"
            ),
        )
        count_summary = "; ".join(
            f"{provider}: {segment_counts[provider]:,} covered road segments"
            + (
                f", {track_counts.get(provider, 0):,} source track fragments"
                if focus is not None and show_source_tracks
                else ""
            )
            for provider in available_providers
        )
        location_summary = (
            "statewide"
            if focus is None
            else (
                f"within {focus[2]:g} km of {focus[0]:.5f}, "
                f"{focus[1]:.5f}"
            )
        )
        st.caption(
            f"{time_label} · {location_summary} · {count_summary}. "
            + (
                "Fast statewide overview. Change the year, road classes, or location "
                "to load detailed vector coverage."
                if use_fast_statewide
                else (
                    "Coverage lines are derived Overture roads; when zoomed, narrow "
                    "solid lines show original provider tracks."
                )
            )
            + (
                " Statewide geometry is generalized to map scale; coordinate searches "
                "retain full detail."
                if focus is None and not use_fast_statewide
                else ""
            )
        )
        if missing_providers:
            st.info(
                f"{', '.join(missing_providers)} {time_label} geometry is still pending. "
                "It will join this map after processing finishes and Refresh data is pressed."
            )
    except Exception as exc:  # keep the analytical charts usable if map I/O fails
        st.warning(f"Covered-road map is temporarily unavailable: {exc}")


def render_explore_tab(
    _statewide: pd.DataFrame,
    available_years: list[int],
    selected_classes: list[str],
    complete_comparison: bool,
) -> None:
    latest_year = max(available_years)
    year_col, cumulative_col = st.columns([1.6, 1])
    focus_year = year_col.select_slider(
        "Imagery year",
        options=available_years,
        value=latest_year,
        help="Choose the capture year used as the end of the map period.",
    )
    cumulative_mode = cumulative_col.toggle(
        "Cumulative coverage",
        value=True,
        key="explore_cumulative_mode",
        help=(
            "On: show imagery from 2020 through the selected year. "
            "Off: show imagery captured only in the selected year."
        ),
    )
    if cumulative_mode:
        years_to_show = [year for year in available_years if year <= focus_year]
        time_label = f"2020–{focus_year} cumulative"
        cumulative_col.caption(f"Showing imagery captured from 2020 through {focus_year}.")
    else:
        years_to_show = [focus_year]
        time_label = str(focus_year)
        cumulative_col.caption(f"Showing imagery captured in {focus_year} only.")
    provider_toggle_cols = st.columns(len(PROVIDER_COLORS))
    providers_to_show = []
    for column, provider in zip(provider_toggle_cols, PROVIDER_COLORS):
        visible = column.checkbox(
            f"{provider} layer",
            value=True,
            key=f"show_{provider.lower()}_layer",
        )
        if visible:
            providers_to_show.append(provider)
    focus_location = None
    if "focus_latitude" in st.session_state and "focus_longitude" in st.session_state:
        focus_location = (
            float(st.session_state["focus_latitude"]),
            float(st.session_state["focus_longitude"]),
            float(st.session_state.get("radius_km", 5)),
        )
    show_source_tracks = bool(st.session_state.get("show_source_tracks", True))
    if cumulative_mode:
        st.caption(
            "Cumulative mode unions unique road segments touched in any included year."
        )
    if not complete_comparison:
        st.caption("One or more statewide provider layers are incomplete.")

    st.markdown('<div class="section-rule"></div>', unsafe_allow_html=True)
    render_covered_roads_map(
        providers_to_show,
        years_to_show,
        time_label,
        selected_classes,
        focus_location,
        show_source_tracks,
    )

    st.markdown('<div class="section-rule"></div>', unsafe_allow_html=True)
    st.subheader("Zoom to a coordinate")
    with st.form("coordinate_search"):
        coordinate_col, radius_col, submit_col = st.columns([2.2, 1, 0.8])
        coordinate_value = coordinate_col.text_input(
            "Latitude, longitude",
            value=st.session_state.get("coordinate_value", ""),
            placeholder="47.6062, -122.3321",
            help="Enter decimal degrees in latitude, longitude order.",
        )
        radius_value = radius_col.select_slider(
            "Search radius",
            options=[1, 2, 5, 10, 20],
            value=int(st.session_state.get("radius_km", 5)),
            format_func=lambda value: f"{value} km",
        )
        submit_col.markdown("&nbsp;", unsafe_allow_html=True)
        zoom_submitted = submit_col.form_submit_button(
            "Zoom",
            use_container_width=True,
            type="primary",
        )
    if zoom_submitted:
        try:
            latitude, longitude = parse_coordinate(coordinate_value)
            st.session_state["coordinate_value"] = coordinate_value
            st.session_state["focus_latitude"] = latitude
            st.session_state["focus_longitude"] = longitude
            st.session_state["radius_km"] = radius_value
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    if focus_location is not None:
        location_col, clear_col = st.columns([4, 1])
        location_col.caption(
            f"Viewing {focus_location[2]:g} km around "
            f"{focus_location[0]:.5f}, {focus_location[1]:.5f}. "
            f"Showing {', '.join(providers_to_show) or 'no provider'} imagery "
            f"for {time_label}."
        )
        if clear_col.button("Statewide view", use_container_width=True):
            for key in ("focus_latitude", "focus_longitude"):
                st.session_state.pop(key, None)
            st.rerun()
        st.checkbox(
            "Show original provider tracks",
            value=True,
            key="show_source_tracks",
            help=(
                "Narrow provider-colored lines are source sequence geometry. "
                "Wide translucent lines are derived Overture-road coverage."
            ),
        )
        st.caption(
            "Map layers: light basemap roads · teal/purple/amber derived road coverage · "
            "narrow provider-colored source tracks · white dot searched coordinate."
        )


def cumulative_view(
    cumulative: pd.DataFrame,
    by_class: pd.DataFrame,
    selected_classes: list[str],
) -> tuple[pd.DataFrame, dict[str, float], float]:
    denominator_by_class = (
        by_class.loc[~by_class["road_class"].eq("ALL")]
        .drop_duplicates("road_class")
        .set_index("road_class")["total_road_km"]
        .astype(float)
        .to_dict()
    )
    selected_denominator = sum(
        denominator_by_class.get(road_class, 0.0) for road_class in selected_classes
    )
    frame = cumulative[cumulative["road_class"].isin(selected_classes)].copy()
    frame = (
        frame.groupby(["provider", "cutoff_year"], as_index=False)
        .agg(
            touched_road_km=("touched_road_km", "sum"),
            segments_touched=("segments_touched", "sum"),
        )
    )
    frame["touched_pct"] = np.where(
        selected_denominator > 0,
        frame["touched_road_km"] / selected_denominator * 100.0,
        0.0,
    )
    return frame, denominator_by_class, selected_denominator


def render_compare_tab(
    cumulative: pd.DataFrame,
    overlap: pd.DataFrame,
    by_class: pd.DataFrame,
    available_years: list[int],
    selected_classes: list[str],
    cutoff_year: int,
) -> None:
    if not selected_classes:
        st.info("Select at least one road class in the filter above.")
        return
    _, denominator_by_class, denominator = cumulative_view(
        cumulative, by_class, selected_classes
    )
    provider_class = cumulative[
        cumulative["cutoff_year"].eq(cutoff_year)
        & cumulative["road_class"].isin(selected_classes)
    ].copy()
    provider_class["total_road_km"] = provider_class["road_class"].map(
        denominator_by_class
    )
    provider_class["touched_pct"] = np.where(
        provider_class["total_road_km"] > 0,
        provider_class["touched_road_km"] / provider_class["total_road_km"] * 100.0,
        0.0,
    )
    totals = (
        provider_class.groupby("provider", as_index=False)
        .agg(touched_road_km=("touched_road_km", "sum"))
    )
    totals["touched_pct"] = np.where(
        denominator > 0, totals["touched_road_km"] / denominator * 100.0, 0.0
    )
    totals = totals.set_index("provider")

    selected_overlap = overlap[overlap["road_class"].isin(selected_classes)].copy()
    mix = (
        selected_overlap.groupby("availability", as_index=False)
        .agg(road_km=("road_km", "sum"), segments=("segments", "sum"))
    )
    union_km = float(mix["road_km"].sum()) if not mix.empty else 0.0
    neither_km = max(0.0, denominator - union_km)
    mix = pd.concat(
        [
            mix,
            pd.DataFrame(
                [{"availability": "Neither", "road_km": neither_km, "segments": np.nan}]
            ),
        ],
        ignore_index=True,
    )
    order = {name: index for index, name in enumerate(
        ["One source", "Two sources", "All three", "Neither"]
    )}
    mix["order"] = mix["availability"].map(order)
    mix["share_pct"] = np.where(
        denominator > 0, mix["road_km"] / denominator * 100.0, 0.0
    )
    combined_pct = union_km / denominator * 100.0 if denominator > 0 else 0.0
    metric_cols = st.columns([1.6, 1, 1, 1])
    metric_cols[0].metric(
        f"Total coverage · {union_km:,.0f} km",
        f"{combined_pct:.2f}%",
    )
    for column, provider in zip(metric_cols[1:], PROVIDER_COLORS):
        if provider in totals.index:
            column.metric(
                f"{provider} · {float(totals.loc[provider, 'touched_road_km']):,.0f} km",
                f"{float(totals.loc[provider, 'touched_pct']):.2f}%",
            )
        else:
            column.metric(provider, "Pending")

    st.subheader("Number of imagery sources across the selected road network")
    st.altair_chart(overlap_chart(mix), use_container_width=True)
    st.caption(
        "Each unique Overture segment is classified by whether one, two, or all three "
        "imagery sources had coverage by the selected cutoff year."
    )
    combined_class = (
        selected_overlap.groupby("road_class", as_index=False)
        .agg(covered_road_km=("road_km", "sum"))
    )
    combined_class["total_road_km"] = combined_class["road_class"].map(
        denominator_by_class
    )
    combined_class["coverage_pct"] = np.where(
        combined_class["total_road_km"] > 0,
        combined_class["covered_road_km"]
        / combined_class["total_road_km"]
        * 100.0,
        0.0,
    )
    st.subheader("Any-source coverage by road class")
    if combined_class.empty:
        st.info("No combined coverage is available for these classes.")
    else:
        st.altair_chart(combined_class_chart(combined_class), use_container_width=True)
    st.caption(
        "Each road segment is counted once when imagery is available from Mapillary, "
        "KartaView, SRView, or any combination of them."
    )

    st.subheader("Provider comparison by road class")
    if provider_class.empty:
        st.info("No cumulative coverage is available for these classes.")
    else:
        st.altair_chart(comparison_class_chart(provider_class), use_container_width=True)


@st.cache_data(show_spinner=False)
def load_city_options(path: Path, version: int) -> pd.DataFrame:
    del version
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as connection:
        return pd.read_sql_query(
            "SELECT city_id, name, kind FROM cities ORDER BY name, kind, slug",
            connection,
        ).set_index("city_id")


@st.cache_data(show_spinner=False, max_entries=128)
def load_city_summary(path: Path, version: int, city_id: int, year: int, mode: str) -> pd.DataFrame:
    del version
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as connection:
        return pd.read_sql_query(
            "SELECT * FROM coverage WHERE city_id = ? AND year = ? AND mode = ?",
            connection,
            params=(city_id, year, mode),
        ).set_index("road_class")


@st.cache_data(show_spinner=False, max_entries=16)
def load_city_map(path: Path, version: int, city_id: int, year: int, mode: str) -> str | None:
    del version
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as connection:
        if connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'city_boundary'"
        ).fetchone() is None:
            return None
        boundary = connection.execute(
            "SELECT geometry FROM city_boundary WHERE city_id = ?", (city_id,)
        ).fetchone()
        if boundary is None:
            return None
        layers = dict(connection.execute(
            """SELECT provider, geometry FROM city_map_period JOIN city_map_layer USING (layer_id)
               WHERE city_id = ? AND year = ? AND mode = ?""",
            (city_id, year, mode),
        ))
    providers = [
        {
            "name": provider,
            "color": color,
            "geometry": base64.b64encode(layers[provider.lower()]).decode("ascii")
            if provider.lower() in layers else None,
        }
        for provider, color in PROVIDER_COLORS.items()
    ]
    return json.dumps(
        {
            "basemap": BASEMAP_STYLE,
            "boundary": base64.b64encode(boundary[0]).decode("ascii"),
            "providers": providers,
        },
        separators=(",", ":"),
    ).replace("<", "\\u003c")


def render_city_map(version: int, city_id: int, year: int, mode: str) -> None:
    from streamlit.components.v1 import html

    data = load_city_map(CITY_COVERAGE_DB, version, city_id, year, mode)
    if data is None:
        st.info("The precomputed city map is unavailable.")
        return
    st.subheader("Coverage map")
    template = CITY_MAP_TEMPLATE.read_text(encoding="utf-8")
    html(template.replace("__CITY_MAP_DATA__", data), height=510)


def render_city_coverage() -> None:
    if not CITY_COVERAGE_DB.is_file():
        st.info("The precomputed city coverage dataset is unavailable.")
        return
    version = file_version(CITY_COVERAGE_DB)
    cities = load_city_options(CITY_COVERAGE_DB, version)
    labels = {
        row.Index: f"{row.name} · {row.kind}"
        for row in cities.itertuples()
    }
    boundary_col, year_col, mode_col = st.columns([2, 1, 1])
    city_id = boundary_col.selectbox(
        "City or processing boundary", list(labels),
        index=None, placeholder="Search for a city", format_func=labels.__getitem__,
    )
    year = year_col.selectbox("Imagery year", list(reversed(YEARS)), key="city_year")
    mode = mode_col.radio("Period", ["Cumulative", "Annual"], horizontal=True, key="city_period")
    if city_id is None:
        st.info("Choose a city or processing boundary to see its coverage.")
        return
    summary = load_city_summary(CITY_COVERAGE_DB, version, city_id, year, mode)
    if summary.empty:
        st.info("This boundary contains no road length in the canonical Overture network.")
        render_city_map(version, city_id, year, mode)
        return
    totals = summary.loc["ALL"]
    period = f"{YEARS[0]}–{year}" if mode == "Cumulative" and year != YEARS[0] else str(year)
    st.subheader(f"{labels[city_id]} · {period}")
    st.caption(f"Overture road network inside the boundary · {totals.road_km:,.2f} km")
    sources = {"Any source": "any", **{provider: provider.lower() for provider in PROVIDER_COLORS}}
    for column, (label, field) in zip(st.columns([1.4, 1, 1, 1]), sources.items()):
        column.metric(f"{label} · {totals[f'{field}_km']:,.2f} km", f"{totals[f'{field}_pct']:.2f}%")

    render_city_map(version, city_id, year, mode)

    st.subheader("Coverage by road class")
    classes = [road_class for road_class in ROAD_CLASS_ORDER if road_class in summary.index]
    classes.extend(sorted(set(summary.index) - set(classes) - {"ALL"}))
    table = summary.loc[classes, ["road_km", *(f"{field}_pct" for field in sources.values())]]
    table.index = table.index.str.replace("_", " ").str.title()
    st.dataframe(
        table.reset_index(names="Road class"),
        hide_index=True,
        use_container_width=True,
        column_config={
            "road_km": st.column_config.NumberColumn("Road network (km)", format="%.2f"),
            **{
                f"{field}_pct": st.column_config.NumberColumn(label, format="%.2f%%")
                for label, field in sources.items()
            },
        },
    )
    st.caption(
        "Coverage uses the in-boundary length of Overture segments touched by imagery during "
        "the selected period. Any source counts each segment once. Undated SRView points "
        "are assigned to 2023."
    )


def main() -> None:
    if not STATEWIDE_CSV.is_file() or not ROAD_CLASS_CSV.is_file():
        st.error("Annual coverage CSVs are not available yet.")
        live_collection_status()
        st.stop()

    statewide = load_csv(str(STATEWIDE_CSV), file_version(STATEWIDE_CSV))
    by_class = load_csv(str(ROAD_CLASS_CSV), file_version(ROAD_CLASS_CSV))
    providers = sorted(
        statewide["provider"].dropna().unique(),
        key=lambda p: list(PROVIDER_COLORS).index(p) if p in PROVIDER_COLORS else 99,
    )
    available_years = [
        int(year)
        for year in sorted(statewide["capture_year"].dropna().astype(int).unique())
    ]
    complete_comparison = set(PROVIDER_COLORS).issubset(providers)

    first_year, latest_year = min(available_years), max(available_years)
    st.markdown(
        f'<div class="coverage-kicker">Washington State · {first_year}–{latest_year}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="coverage-title">Street-view coverage across Washington</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="coverage-subtitle">
        See where Washington's roads have street-view imagery—and where the map
        still goes dark. Compare Mapillary, KartaView, and WSDOT SRView coverage across the
        Overture road network, by year and road class.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<span class="status-chip">Analysis snapshot · {latest_data_time()}</span>',
        unsafe_allow_html=True,
    )
    report_view = st.radio(
        "Coverage area", ["Statewide", "City coverage"], horizontal=True,
        key="coverage_area",
    )
    if report_view == "City coverage":
        render_city_coverage()
        return
    if not complete_comparison:
        st.warning("One or more provider datasets are incomplete; comparison results may be partial.")

    road_options = [
        rc
        for rc in ROAD_CLASS_ORDER
        if rc in set(by_class.loc[~by_class["road_class"].eq("ALL"), "road_class"])
    ]
    if "selected_road_classes" not in st.session_state:
        st.session_state["selected_road_classes"] = road_options
    selected_before = [
        road_class
        for road_class in st.session_state["selected_road_classes"]
        if road_class in road_options
    ]
    with st.expander(
        f"Road classes · {len(selected_before)} of {len(road_options)} selected"
    ):
        selected_classes = st.multiselect(
            "Road classes included in every map and metric",
            road_options,
            key="selected_road_classes",
        )
    denominator_by_class = (
        by_class.loc[~by_class["road_class"].eq("ALL")]
        .drop_duplicates("road_class")
        .set_index("road_class")["total_road_km"]
        .astype(float)
        .to_dict()
    )
    selected_road_km = sum(
        denominator_by_class.get(road_class, 0.0) for road_class in selected_classes
    )
    selection_name = (
        "All road classes"
        if len(selected_classes) == len(road_options)
        else (
            "1 road class"
            if len(selected_classes) == 1
            else f"{len(selected_classes)} road classes"
        )
    )
    st.caption(f"Road network in view: {selection_name} · {selected_road_km:,.0f} km")

    if not CUMULATIVE_CSV.is_file() or not OVERLAP_CSV.is_file():
        st.error("The packaged cumulative comparison tables are missing.")
        st.stop()
    cumulative = load_cumulative_coverage(
        str(CUMULATIVE_CSV), file_version(CUMULATIVE_CSV)
    )

    st.markdown('<div class="section-rule"></div>', unsafe_allow_html=True)
    explore_tab, compare_tab = st.tabs(["Explore", "Compare"])
    with explore_tab:
        render_explore_tab(
            statewide,
            available_years,
            selected_classes,
            complete_comparison,
        )
    with compare_tab:
        compare_year = st.select_slider(
            "Compare coverage through year",
            options=available_years,
            value=max(available_years),
            key="compare_cutoff_year",
        )
        overlap = load_cumulative_overlap(
            str(OVERLAP_CSV),
            file_version(OVERLAP_CSV),
            compare_year,
        )
        render_compare_tab(
            cumulative,
            overlap,
            by_class,
            available_years,
            selected_classes,
            compare_year,
        )

    st.markdown('<div class="section-rule"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="method-note">
        <strong>How to read this dashboard.</strong> Cumulative views and Compare
        count each canonical road segment once, beginning with the first year in
        which a provider touches it. Coverage indicates imagery availability—not
        image quality, field of view, or current accessibility. KartaView tracks
        and SRView stations are reconstructed as tracks; gaps greater than 100
        metres are not joined. SRView points without capture timestamps are
        assigned to 2023 for this analysis.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
