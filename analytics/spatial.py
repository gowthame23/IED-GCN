"""Map work for the landslide data.

1. Find each event's country from its point (Natural Earth borders).
2. Check that against the country names already in the data.
3. Flip seasons for the southern half of the world.
4. Find big earthquakes (M6+, USGS) near each event in place and time.
"""

import json
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from pathlib import Path
from typing import Dict, Any, Tuple

# Fallback country regex for unassigned or coastal points
FALLBACK_COUNTRY_PATTERNS = {
    "united states": r"\b(usa?|united states|california|oregon|washington|alaska|colorado|north carolina|kentucky|tennessee|virginia|west virginia|puerto rico)\b",
    "canada": r"\b(canada|british columbia|alberta|quebec|ontario)\b",
    "india": r"\b(india|kerala|uttarakhand|himachal|kashmir|assam|sikkim|maharashtra|meghalaya|tamil nadu)\b",
    "philippines": r"\b(philippines|luzon|mindanao|visayas|leyte|benguet)\b",
    "indonesia": r"\b(indonesia|java|sumatra|bali|sulawesi)\b",
    "china": r"\b(china|sichuan|yunnan|gansu|guizhou|tibet|xinjiang)\b",
    "nepal": r"\b(nepal|kathmandu|pokhara|sindhupalchok)\b",
    "italy": r"\b(italy|italia|sicily|alps|campania|liguria)\b",
    "colombia": r"\b(colombia|antioquia|medellin|bogota|cundinamarca)\b",
    "mexico": r"\b(mexico|oaxaca|chiapas|veracruz|guerrero)\b",
    "brazil": r"\b(brazil|brasil|rio de janeiro|sao paulo|petropolis)\b",
    "japan": r"\b(japan|nippon|honshu|kyushu|hokkaido)\b",
    "united kingdom": r"\b(uk|united kingdom|scotland|wales|england)\b",
    "vietnam": r"\b(vietnam|viet nam|da nang|quang nam)\b",
    "peru": r"\b(peru|cusco|lima|ancash)\b",
    "guatemala": r"\b(guatemala|san marcos|huehuetenango)\b",
}


def load_natural_earth_boundaries(geojson_path: Path) -> gpd.GeoDataFrame:
    """Loads Natural Earth admin-0 country boundaries into GeoDataFrame."""
    if not geojson_path.exists():
        raise FileNotFoundError(f"Natural Earth GeoJSON not found at: {geojson_path}")
    gdf = gpd.read_file(geojson_path)
    if gdf.crs is None:
        gdf.set_crs(epsg=4326, inplace=True)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    return gdf


def run_spatial_country_assignment(
    df: pd.DataFrame, world_gdf: gpd.GeoDataFrame
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Performs Point-in-Polygon spatial join against Natural Earth boundaries.
    Validates on rows with known country, falls back to regex for coastal/offshore,
    and logs assignment method for every row.
    """
    df_out = df.copy()

    # Identify known catalog country
    df_out["raw_country"] = df_out["country_name"].fillna("").astype(str).str.strip()
    df_out["has_known_country"] = ~df_out["raw_country"].isin(
        ["", "unknown", "Unknown", "None", "nan"]
    )

    # Create GeoDataFrame for landslide points
    valid_coords = df_out["latitude"].notna() & df_out["longitude"].notna()
    geometry = [
        Point(xy) if vc else None
        for xy, vc in zip(zip(df_out["longitude"], df_out["latitude"]), valid_coords)
    ]
    points_gdf = gpd.GeoDataFrame(df_out, geometry=geometry, crs="EPSG:4326")

    # Spatial Join
    joined = gpd.sjoin(
        points_gdf[valid_coords],
        world_gdf[["name", "ISO3166-1-Alpha-2", "ISO3166-1-Alpha-3", "geometry"]],
        how="left",
        predicate="intersects",
    )
    # Deduplicate in case of overlapping border polygons
    joined = joined[~joined.index.duplicated(keep="first")]

    df_out["pip_country"] = joined["name"].fillna("")
    df_out["pip_iso3"] = joined["ISO3166-1-Alpha-3"].fillna("")
    df_out["pip_iso2"] = joined["ISO3166-1-Alpha-2"].fillna("").astype(str)

    # Canonical country names: the catalog and Natural Earth spell some countries differently
    # (e.g. 'United States' vs 'United States of America', 'Myanmar [Burma]' vs 'Myanmar').
    # Map every Natural Earth country to the catalog's own spelling through the ISO alpha-2 code so
    # one country never appears under two names. Fall back to the Natural Earth name if the catalog
    # has no row with that code.
    known = df_out[df_out["has_known_country"] & df_out["country_code"].notna()]
    code_to_name = (
        known.groupby(known["country_code"].astype(str).str.upper())["raw_country"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    df_out["pip_country_canonical"] = [
        code_to_name.get(iso2.upper(), name)
        if (iso2 and iso2 not in ("-99", "-1"))
        else name
        for iso2, name in zip(df_out["pip_iso2"], df_out["pip_country"])
    ]

    # Validation on rows with known country
    val_subset = df_out[
        df_out["has_known_country"] & (df_out["pip_country"] != "")
    ].copy()
    raw_lower = val_subset["raw_country"].str.lower().tolist()
    pip_lower = val_subset["pip_country"].str.lower().tolist()

    matches_list = []
    for r, p in zip(raw_lower, pip_lower):
        matched = (r == p) or (r in p) or (p in r)
        if (r == "united states") and ("united states" in p):
            matched = True
        elif (r == "vietnam") and ("viet nam" in p):
            matched = True
        matches_list.append(matched)

    validation_accuracy = float(np.mean(matches_list)) if len(matches_list) > 0 else 0.0

    # Final assignment logic:
    # 1. If raw country is present and valid, retain it as 'original'
    # 2. Else if PIP found a polygon, assign pip_country as 'point_in_polygon'
    # 3. Else evaluate fallback regex on location_description / event_title as 'regex_fallback'
    # 4. Else 'unknown'
    assigned_countries = []
    assignment_methods = []

    for idx, row in df_out.iterrows():
        raw_c = row["raw_country"]
        pip_c = row["pip_country"]

        if row["has_known_country"]:
            assigned_countries.append(raw_c)
            assignment_methods.append("original_catalog")
        elif pip_c != "":
            assigned_countries.append(row["pip_country_canonical"])
            assignment_methods.append("point_in_polygon")
        else:
            # Fallback regex
            text_context = f"{row.get('location_description', '')} {row.get('event_title', '')} {row.get('admin_division_name', '')}".lower()
            regex_assigned = None
            for c_name, pattern in FALLBACK_COUNTRY_PATTERNS.items():
                import re

                if re.search(pattern, text_context):
                    regex_assigned = c_name.title()
                    break
            if regex_assigned:
                assigned_countries.append(regex_assigned)
                assignment_methods.append("regex_fallback")
            else:
                assigned_countries.append("Unknown")
                assignment_methods.append("unassigned_unknown")

    df_out["assigned_country"] = assigned_countries
    df_out["country_assignment_method"] = assignment_methods

    method_counts = pd.Series(assignment_methods).value_counts().to_dict()

    summary = {
        "total_events": len(df_out),
        "known_catalog_country_count": int(df_out["has_known_country"].sum()),
        "pip_matches_count": int((df_out["pip_country"] != "").sum()),
        "validation_sample_size": len(val_subset),
        "validation_accuracy_score": round(validation_accuracy, 4),
        "assignment_methods_breakdown": method_counts,
        "final_unknown_country_count": int(
            (df_out["assigned_country"] == "Unknown").sum()
        ),
    }

    return df_out, summary


def apply_hemisphere_aware_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes hemisphere-aware meteorological seasons:
    Northern Hemisphere (lat >= 0):
      - Winter: Dec, Jan, Feb
      - Spring: Mar, Apr, May
      - Summer: Jun, Jul, Aug
      - Fall: Sep, Oct, Nov
    Southern Hemisphere (lat < 0):
      - Summer: Dec, Jan, Feb
      - Fall: Mar, Apr, May
      - Winter: Jun, Jul, Aug
      - Spring: Sep, Oct, Nov
    """
    df_out = df.copy()
    dates = pd.to_datetime(df_out["event_date"], errors="coerce")
    months = dates.dt.month
    lats = df_out["latitude"].fillna(0)

    is_south = lats < 0
    df_out["is_southern_hemisphere"] = is_south.astype(int)
    df_out["event_month"] = months

    # Assign season
    seasons = []
    for m, south in zip(months, is_south):
        if pd.isna(m):
            seasons.append("Unknown")
        elif not south:
            # North
            if m in [12, 1, 2]:
                seasons.append("Winter")
            elif m in [3, 4, 5]:
                seasons.append("Spring")
            elif m in [6, 7, 8]:
                seasons.append("Summer")
            else:
                seasons.append("Fall")
        else:
            # South
            if m in [12, 1, 2]:
                seasons.append("Summer")
            elif m in [3, 4, 5]:
                seasons.append("Fall")
            elif m in [6, 7, 8]:
                seasons.append("Winter")
            else:
                seasons.append("Spring")

    df_out["hemisphere_aware_season"] = seasons
    return df_out


def link_usgs_earthquake_proximity(
    landslides_df: pd.DataFrame,
    usgs_geojson_path: Path,
    distance_threshold_km: float = 200.0,
    time_window_days: int = 7,
) -> pd.DataFrame:
    """
    Checks proximity between landslide events and major USGS earthquakes (M >= 6.0).
    Adds 'nearest_quake_dist_km', 'nearest_quake_mag', 'quake_correlated_flag'.
    """
    df_out = landslides_df.copy()
    df_out["quake_linked_flag"] = 0
    df_out["nearest_quake_dist_km"] = np.nan
    df_out["nearest_quake_mag"] = np.nan

    if not usgs_geojson_path.exists():
        print("[!] USGS earthquake GeoJSON missing, skipping spatial link.")
        return df_out

    with open(usgs_geojson_path, "r", encoding="utf-8") as f:
        quake_data = json.load(f)

    quake_rows = []
    for feat in quake_data.get("features", []):
        props = feat.get("properties", {})
        geom = feat.get("geometry", {})
        coords = geom.get("coordinates", [0, 0])
        q_time = pd.to_datetime(props.get("time", 0), unit="ms", errors="coerce")
        quake_rows.append(
            {
                "quake_id": feat.get("id"),
                "quake_time": q_time,
                "quake_lon": coords[0],
                "quake_lat": coords[1],
                "magnitude": props.get("mag", 0.0),
            }
        )

    quake_df = pd.DataFrame(quake_rows)
    if quake_df.empty:
        return df_out

    # Haversine vectorized calculation
    def haversine_np(lon1, lat1, lon2, lat2):
        lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = (
            np.sin(dlat / 2.0) ** 2
            + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
        )
        c = 2 * np.arcsin(np.sqrt(a))
        return 6371.0 * c

    ls_dates = pd.to_datetime(df_out["event_date"], errors="coerce")
    linked_flags = []
    nearest_dists = []
    nearest_mags = []

    # Filter to events that claim earthquake trigger or have missing trigger
    for idx, row in df_out.iterrows():
        l_date = ls_dates.iloc[idx]
        l_lat = row["latitude"]
        l_lon = row["longitude"]

        if pd.isna(l_date) or pd.isna(l_lat) or pd.isna(l_lon):
            linked_flags.append(0)
            nearest_dists.append(np.nan)
            nearest_mags.append(np.nan)
            continue

        # Filter quakes within time window
        time_diff = (quake_df["quake_time"] - l_date).dt.total_seconds().abs() / 86400.0
        time_mask = time_diff <= time_window_days
        q_subset = quake_df[time_mask]

        if q_subset.empty:
            linked_flags.append(0)
            nearest_dists.append(np.nan)
            nearest_mags.append(np.nan)
        else:
            dists = haversine_np(
                l_lon, l_lat, q_subset["quake_lon"].values, q_subset["quake_lat"].values
            )
            min_idx = np.argmin(dists)
            min_dist = dists[min_idx]
            best_mag = q_subset["magnitude"].iloc[min_idx]

            linked_flags.append(1 if min_dist <= distance_threshold_km else 0)
            nearest_dists.append(round(float(min_dist), 2))
            nearest_mags.append(float(best_mag))

    df_out["quake_linked_flag"] = linked_flags
    df_out["nearest_quake_dist_km"] = nearest_dists
    df_out["nearest_quake_mag"] = nearest_mags

    return df_out
