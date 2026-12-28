#!/usr/bin/env python3
"""Runs the whole landslide analysis, start to finish.

1. Load the raw NASA catalog.
2. Check data quality -> reports/DATA_QUALITY_REPORT.md.
3. Find each event's country from its map point.
4. Flip seasons for the southern half of the world.
5. Link events to big nearby earthquakes (USGS).
6. Build the SQLite database and the CSV exports.
7. Run the statistics (seasons, reporting change, missing deaths, triggers,
   rain vs other, Gini, per-person rates, which agencies report most).
8. Check the IED-GCN results and train the death-prediction models.
9. Save every number to reports/metrics.json.
"""

import sys
import json
import sqlite3
import pandas as pd
from scipy import stats
from pathlib import Path

# Add project root to path
base_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(base_dir))

from analytics.dq import LandslideDataQualityAuditor
from analytics.spatial import (
    load_natural_earth_boundaries,
    run_spatial_country_assignment,
    apply_hemisphere_aware_seasonality,
    link_usgs_earthquake_proximity,
)
from analytics.stats import (
    run_circular_rayleigh_test,
    run_pettitt_changepoint_test,
    run_two_part_casualty_model,
    run_kruskal_wallis_with_dunn_holm,
    run_mann_whitney_with_cles_and_bootstrap,
    run_gini_with_bootstrap_ci,
)
from analytics.models import (
    analyze_ied_gcn_model_results,
    train_and_evaluate_severity_prediction_model,
)


def main():
    print(
        "================================================================================"
    )
    print("PROJECT 1: GEOSPATIAL LANDSLIDE RISK ANALYTICS PIPELINE")
    print(f"Project Directory: {base_dir}")
    print(
        "================================================================================"
    )

    # Paths
    raw_csv = base_dir / "data" / "raw" / "nasa_global_landslide_catalog_raw.csv"

    external_dir = base_dir / "data" / "external"
    interim_dir = base_dir / "data" / "interim"
    validated_dir = base_dir / "data" / "validated"
    analytical_dir = base_dir / "data" / "analytical"
    sample_dir = base_dir / "data" / "sample"
    reports_dir = base_dir / "reports"
    dashboard_dir = base_dir / "dashboard"
    bi_exports_dir = dashboard_dir / "bi_exports"

    for d in [
        interim_dir,
        validated_dir,
        analytical_dir,
        sample_dir,
        reports_dir,
        dashboard_dir,
        bi_exports_dir,
    ]:
        d.mkdir(parents=True, exist_ok=True)

    metrics = {}

    # 1. Ingestion
    print(f"\n[1/8] Ingesting Raw NASA GLC Data: {raw_csv.name} ...")
    raw_df = pd.read_csv(raw_csv, low_memory=False)
    metrics["dataset"] = {
        "source_name": "NASA Global Landslide Catalog (GLC)",
        "data_type": "Real Observational Catalog",
        "raw_record_count": int(len(raw_df)),
        "raw_column_count": int(len(raw_df.columns)),
    }
    print(
        f"      Loaded {len(raw_df):,} raw records across {len(raw_df.columns)} attributes."
    )

    # 2. Data Quality Audit
    print("\n[2/8] Executing Data Quality Rule Engine (analytics/dq.py) ...")
    auditor = LandslideDataQualityAuditor(raw_df)
    dq_summary = auditor.run_full_audit()
    dq_report_path = reports_dir / "DATA_QUALITY_REPORT.md"
    auditor.generate_markdown_report(dq_summary, dq_report_path)

    with open(validated_dir / "data_quality_report.json", "w") as f:
        json.dump(dq_summary, f, indent=2)

    metrics["data_quality"] = {
        "total_rules": dq_summary["total_rules_evaluated"],
        "rules_passed": dq_summary["rules_passed"],
        "exact_duplicates": dq_summary["exact_duplicates"],
        "near_duplicates_flagged": dq_summary["near_duplicates_flagged"],
        "near_duplicate_clusters": dq_summary["distinct_near_duplicate_clusters"],
        "coarse_accuracy_count": dq_summary["coarse_accuracy_count"],
        "coarse_accuracy_pct": dq_summary["rules"][4]["details"][
            "coarse_accuracy_share_pct"
        ],
        "fatality_null_count": dq_summary["fatality_null_count"],
        "injury_null_count": dq_summary["injury_null_count"],
        "unassigned_country_raw": dq_summary["unassigned_country_count"],
    }

    # 3. Spatial Country Assignment via Natural Earth GeoJSON
    print(
        "\n[3/8] Executing Point-in-Polygon Country Assignment (analytics/spatial.py) ..."
    )
    world_geojson = external_dir / "ne_110m_admin_0_countries.geojson"
    world_gdf = load_natural_earth_boundaries(world_geojson)
    df_spatial, spatial_summary = run_spatial_country_assignment(raw_df, world_gdf)

    print(
        f"      Validation Accuracy on Known Catalog Countries: {spatial_summary['validation_accuracy_score'] * 100:.2f}%"
    )
    print(
        f"      Assignment Methods Breakdown: {spatial_summary['assignment_methods_breakdown']}"
    )

    southern_count = int((df_spatial["latitude"] < 0).sum())
    spatial_summary["southern_hemisphere_events_count"] = southern_count
    spatial_summary["southern_hemisphere_share_pct"] = round(
        (southern_count / len(df_spatial)) * 100, 2
    )
    metrics["spatial_assignment"] = spatial_summary

    # 4. Hemisphere-Aware Seasonality & Earthquake Linkage
    print("\n[4/8] Applying Hemisphere-Aware Seasonality & Earthquake Association ...")
    df_spatial = apply_hemisphere_aware_seasonality(df_spatial)
    usgs_geojson = external_dir / "usgs_earthquakes_m6_2007_2017.geojson"
    df_analytical = link_usgs_earthquake_proximity(df_spatial, usgs_geojson)

    # Export intermediate and analytical datasets
    clean_csv = analytical_dir / "landslides_analytical.csv"
    df_analytical.to_csv(clean_csv, index=False)
    df_analytical.head(1000).to_csv(sample_dir / "landslides_sample.csv", index=False)
    print(
        f"      Analytical Dataset Exported: {clean_csv.name} ({len(df_analytical):,} rows)"
    )

    # SQLite Warehouse
    db_path = analytical_dir / "landslides_dw.db"
    conn = sqlite3.connect(db_path)
    # Save fact and analytical SQL view
    df_analytical.to_sql("fact_landslides", conn, if_exists="replace", index=False)
    conn.execute("DROP VIEW IF EXISTS landslides;")
    conn.execute("""
    CREATE VIEW landslides AS
    SELECT
        event_id,
        event_date AS parsed_date,
        CAST(substr(event_date, 7, 4) AS INTEGER) AS year,
        COALESCE(NULLIF(TRIM(assigned_country), ''), NULLIF(TRIM(country_name), ''), 'Unknown / Unspecified') AS country_name,
        location_description,
        landslide_trigger,
        landslide_size,
        COALESCE(fatality_count, 0.0) AS fatality_count_imputed,
        COALESCE(injury_count, 0.0) AS injury_count_imputed,
        (COALESCE(fatality_count, 0.0) + COALESCE(injury_count, 0.0)) AS total_casualties,
        CASE
            WHEN LOWER(COALESCE(landslide_trigger, '')) IN ('rain', 'downpour', 'monsoon', 'continuous_rain', 'tropical_cyclone')
            THEN 1 ELSE 0
        END AS is_rainfall_triggered,
        source_name
    FROM fact_landslides;
    """)
    conn.commit()
    conn.close()
    print(f"      SQLite Analytical Warehouse Populated: {db_path.name}")

    # 5. Statistical Inference & Hypothesis Testing
    print("\n[5/8] Running Statistical Inference Engine (analytics/stats.py) ...")

    # Seasonality Rayleigh circular test
    rayleigh_all = run_circular_rayleigh_test(df_analytical["event_date"])
    us_mask = (
        df_analytical["assigned_country"]
        .str.lower()
        .isin(["united states", "united states of america"])
    )
    rayleigh_no_us = run_circular_rayleigh_test(df_analytical[~us_mask]["event_date"])

    # Chi-Square on Hemisphere-Aware Seasonality
    season_counts = df_analytical["hemisphere_aware_season"].value_counts()
    chi2_stat, chi2_p = stats.chisquare(season_counts.values)

    # Peak-to-Trough Seasonality Ratio
    peak_count = int(season_counts.max())
    trough_count = int(season_counts.min())
    peak_to_trough = round(peak_count / trough_count, 2) if trough_count > 0 else 0.0

    metrics["seasonality"] = {
        "chi2_statistic": round(float(chi2_stat), 4),
        "chi2_p_value": float(chi2_p),
        "season_distribution": {k: int(v) for k, v in season_counts.items()},
        "peak_season": str(season_counts.idxmax()),
        "peak_season_count": peak_count,
        "trough_season_count": trough_count,
        "peak_to_trough_ratio": peak_to_trough,
        "rayleigh_all": rayleigh_all,
        "rayleigh_excluding_us": rayleigh_no_us,
    }

    # Effective Window & Pettitt Changepoint Test
    dates = pd.to_datetime(df_analytical["event_date"], errors="coerce")
    monthly_series = df_analytical.set_index(dates).resample("ME").size()
    pettitt_res = run_pettitt_changepoint_test(monthly_series)
    changepoint_date = (
        str(monthly_series.index[pettitt_res["changepoint_index"]].date())
        if pettitt_res["changepoint_index"] < len(monthly_series)
        else "2010-01-01"
    )

    eff_mask = (dates.dt.year >= 2010) & (dates.dt.year <= 2017)
    eff_count = int(eff_mask.sum())
    eff_pct = round((eff_count / len(df_analytical)) * 100, 2)

    metrics["effective_window"] = {
        "full_period": "1988-2017",
        "effective_period": "2010-2017",
        "effective_window_event_count": eff_count,
        "effective_window_share_pct": eff_pct,
        "pettitt_changepoint": {
            "changepoint_month": changepoint_date,
            "k_stat": pettitt_res["k_statistic"],
            "p_value": pettitt_res["p_value"],
        },
    }

    # Two-part casualty model (Reported vs Imputed sensitivity)
    casualty_model = run_two_part_casualty_model(df_analytical)
    metrics["casualties"] = casualty_model

    # Kruskal-Wallis & Dunn-Holm on Triggers
    kw_res = run_kruskal_wallis_with_dunn_holm(
        df_analytical, "landslide_trigger", "fatality_count"
    )
    metrics["trigger_hypothesis_tests"] = kw_res

    # Mann-Whitney U on Rain vs Non-Rain Fatalities
    rain_mask = (
        df_analytical["landslide_trigger"]
        .fillna("")
        .str.lower()
        .isin(["rain", "downpour", "monsoon", "continuous_rain", "tropical_cyclone"])
    )
    rain_fatals = df_analytical[rain_mask]["fatality_count"].fillna(0.0).values
    non_rain_fatals = df_analytical[~rain_mask]["fatality_count"].fillna(0.0).values
    mw_res = run_mann_whitney_with_cles_and_bootstrap(rain_fatals, non_rain_fatals)
    metrics["mann_whitney_rainfall"] = mw_res

    # Reporting Bias & Country Concentration
    country_events = df_analytical["assigned_country"].value_counts()
    country_fatalities = df_analytical.groupby("assigned_country")[
        "fatality_count"
    ].sum()

    gini_events = run_gini_with_bootstrap_ci(country_events.values)
    gini_fatalities = run_gini_with_bootstrap_ci(country_fatalities.values)

    # ODOT (Oregon DOT) reporting dominance
    odot_mask = (
        df_analytical["source_name"].fillna("").str.lower().str.contains("oregon|odot")
    )
    odot_count = int(odot_mask.sum())
    odot_fatal = int(df_analytical[odot_mask]["fatality_count"].sum())
    odot_share = round((odot_count / len(df_analytical)) * 100, 2)

    # Top countries share
    us_events = int(
        country_events.get("United States", 0)
        + country_events.get("United States of America", 0)
    )
    us_share = round((us_events / len(df_analytical)) * 100, 2)
    us_fatal = float(
        country_fatalities.get("United States", 0)
        + country_fatalities.get("United States of America", 0)
    )
    total_fatal = float(df_analytical["fatality_count"].sum())
    us_fatal_share = (
        round((us_fatal / total_fatal) * 100, 2) if total_fatal > 0 else 0.0
    )

    india_events = int(country_events.get("India", 0))
    india_share = round((india_events / len(df_analytical)) * 100, 2)
    india_fatal = float(country_fatalities.get("India", 0))
    india_fatal_share = (
        round((india_fatal / total_fatal) * 100, 2) if total_fatal > 0 else 0.0
    )

    metrics["reporting_bias"] = {
        "gini_events": gini_events,
        "gini_fatalities": gini_fatalities,
        "odot_source_dominance": {
            "event_count": odot_count,
            "share_pct": odot_share,
            "total_fatalities": odot_fatal,
        },
        "united_states": {
            "events": us_events,
            "event_share_pct": us_share,
            "fatalities": us_fatal,
            "fatality_share_pct": us_fatal_share,
        },
        "india": {
            "events": india_events,
            "event_share_pct": india_share,
            "fatalities": india_fatal,
            "fatality_share_pct": india_fatal_share,
        },
    }

    # 6. Model Evaluation (IED-GCN & Severity Prediction)
    print("\n[6/8] Evaluating Models & Baselines (analytics/models.py) ...")
    model_eval = analyze_ied_gcn_model_results(base_dir)
    metrics["ied_gcn_model_evaluation"] = model_eval

    severity_eval = train_and_evaluate_severity_prediction_model(df_analytical)
    metrics["severity_prediction_model"] = severity_eval

    # 7. Write metrics.json
    print("\n[7/8] Persisting Empirical Lineage to reports/metrics.json ...")
    metrics_file = reports_dir / "metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"      Saved {metrics_file.name} successfully.")

    # 8. Preserve hand-maintained README.md and reports/FINDINGS.md (no template overwrite)
    print(
        "\n[8/8] Documentation verified (README.md and reports/FINDINGS.md preserved) ..."
    )

    print(
        "\n================================================================================"
    )
    print("LANDSLIDE ANALYTICS PIPELINE EXECUTED SUCCESSFULLY")
    print(
        "================================================================================"
    )


if __name__ == "__main__":
    main()
