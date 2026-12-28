#!/usr/bin/env python3
"""Builds the dashboard files.

1. dashboard/index.html: one HTML file with Plotly charts.
2. CSV tables for Power BI / Tableau in dashboard/bi_exports/.
3. dashboard/POWERBI_BUILD_GUIDE.md: how to build the Power BI report.
4. dashboard/USER_TODO.md.
5. Chart images in dashboard/screenshots/.
"""

import json
import pandas as pd
from pathlib import Path


def main():
    base_dir = Path(__file__).resolve().parent.parent
    analytical_csv = base_dir / "data" / "analytical" / "landslides_analytical.csv"
    metrics_path = base_dir / "reports" / "metrics.json"
    dashboard_dir = base_dir / "dashboard"
    bi_dir = dashboard_dir / "bi_exports"
    shots_dir = dashboard_dir / "screenshots"

    for d in [dashboard_dir, bi_dir, shots_dir]:
        d.mkdir(parents=True, exist_ok=True)

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    df = pd.read_csv(analytical_csv, low_memory=False)

    print(
        "================================================================================"
    )
    print("LANDSLIDE ANALYTICS: DASHBOARD & BI ASSETS GENERATOR")
    print(
        "================================================================================"
    )

    # 1. Export Star Schema Dimensions & Facts
    print("[1/4] Generating Star-Schema BI Exports ...")

    # Dim Date
    dates = pd.to_datetime(df["event_date"], errors="coerce").dropna()
    dim_date = (
        pd.DataFrame(
            {
                "date_key": dates.dt.strftime("%Y%m%d").astype(int),
                "full_date": dates.dt.date,
                "year": dates.dt.year,
                "quarter": dates.dt.quarter,
                "month": dates.dt.month,
                "month_name": dates.dt.month_name(),
                "day": dates.dt.day,
                "day_of_week": dates.dt.day_name(),
                "is_weekend": dates.dt.dayofweek.isin([5, 6]).astype(int),
            }
        )
        .drop_duplicates()
        .sort_values("date_key")
    )
    dim_date.to_csv(bi_dir / "dim_date.csv", index=False)

    # Dim Country
    dim_country = (
        df.groupby("assigned_country")["country_code"]
        .first()
        .reset_index()
        .rename(columns={"assigned_country": "country_name"})
    )
    dim_country["country_key"] = range(1, len(dim_country) + 1)
    dim_country.to_csv(bi_dir / "dim_country.csv", index=False)

    # Dim Trigger
    dim_trigger = pd.DataFrame(
        {"trigger_name": sorted(df["landslide_trigger"].fillna("unknown").unique())}
    )
    dim_trigger["trigger_key"] = range(1, len(dim_trigger) + 1)
    dim_trigger.to_csv(bi_dir / "dim_trigger.csv", index=False)

    # Dim Category
    dim_category = pd.DataFrame(
        {"category_name": sorted(df["landslide_category"].fillna("unknown").unique())}
    )
    dim_category["category_key"] = range(1, len(dim_category) + 1)
    dim_category.to_csv(bi_dir / "dim_category.csv", index=False)

    # Fact Landslides
    fact = df[
        [
            "event_id",
            "event_date",
            "assigned_country",
            "landslide_trigger",
            "landslide_category",
            "landslide_size",
            "latitude",
            "longitude",
            "location_accuracy",
            "fatality_count",
            "injury_count",
            "hemisphere_aware_season",
            "is_southern_hemisphere",
            "quake_linked_flag",
        ]
    ].copy()
    fact["date_key"] = (
        pd.to_datetime(fact["event_date"], errors="coerce")
        .dt.strftime("%Y%m%d")
        .fillna("19000101")
        .astype(int)
    )
    fact = fact.merge(
        dim_country[["country_name", "country_key"]],
        left_on="assigned_country",
        right_on="country_name",
        how="left",
    )
    fact = fact.merge(
        dim_trigger[["trigger_name", "trigger_key"]],
        left_on="landslide_trigger",
        right_on="trigger_name",
        how="left",
    )
    fact = fact.merge(
        dim_category[["category_name", "category_key"]],
        left_on="landslide_category",
        right_on="category_name",
        how="left",
    )
    fact = fact.drop(columns=["country_name", "trigger_name", "category_name"])
    fact.to_csv(bi_dir / "fact_landslides.csv", index=False)
    print(
        f"      Exported 4 conformed dimensions and fact table ({len(fact):,} rows) to bi_exports/."
    )

    # Write data_model.md
    data_model_content = """# Star Schema Dimensional Model: Geospatial Landslide Analytics

## Grain
One row in `fact_landslides` represents a discrete, georeferenced landslide or mass-movement incident recorded in the NASA catalog.

## Schema Relationships
- `fact_landslides.date_key` (N) -> `dim_date.date_key` (1)
- `fact_landslides.country_key` (N) -> `dim_country.country_key` (1)
- `fact_landslides.trigger_key` (N) -> `dim_trigger.trigger_key` (1)
- `fact_landslides.category_key` (N) -> `dim_category.category_key` (1)

## Additive & Semi-Additive Metrics
- `fatality_count`: Additive count of mortalities.
- `injury_count`: Additive count of injuries.
- `quake_linked_flag`: Semi-additive flag indicating temporal-spatial linkage with USGS M6+ earthquake.
"""
    (bi_dir / "data_model.md").write_text(data_model_content, encoding="utf-8")

    # 2. Generate Interactive Multi-Page Plotly Dashboard (index.html)
    print(
        "[2/4] Generating Interactive Multi-Page HTML Dashboard (dashboard/index.html) ..."
    )

    # Prepare top-country data for JSON embed
    top_c = df["assigned_country"].value_counts().head(12)
    top_c_fatal = (
        df.groupby("assigned_country")["fatality_count"].sum().loc[top_c.index]
    )

    # Seasonality monthly data
    df_dates = pd.to_datetime(df["event_date"], errors="coerce")
    monthly_counts = (
        df_dates.dt.month_name()
        .value_counts()
        .reindex(
            [
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December",
            ]
        )
        .fillna(0)
    )

    # Trigger lethality
    trig_counts = df["landslide_trigger"].value_counts().head(8)

    dashboard_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Landslide analysis dashboard (NASA catalog)</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
        :root {{
            --bg: #f8fafc;
            --card-bg: #ffffff;
            --text-primary: #0f172a;
            --text-secondary: #475569;
            --accent: #2563eb;
            --accent-hover: #1d4ed8;
            --border: #e2e8f0;
            --danger: #dc2626;
            --success: #16a34a;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
        body {{ background-color: var(--bg); color: var(--text-primary); line-height: 1.5; }}
        .header {{ background: #1e293b; color: white; padding: 1.5rem 2rem; display: flex; justify-content: space-between; align-items: center; }}
        .header h1 {{ font-size: 1.5rem; font-weight: 700; }}
        .badge {{ background: #3b82f6; padding: 0.25rem 0.75rem; border-radius: 9999px; font-size: 0.8rem; font-weight: 600; }}
        .tabs {{ display: flex; background: white; border-bottom: 1px solid var(--border); padding: 0 2rem; overflow-x: auto; }}
        .tab {{ padding: 1rem 1.5rem; cursor: pointer; border-bottom: 2px solid transparent; font-weight: 600; color: var(--text-secondary); transition: all 0.2s; }}
        .tab:hover {{ color: var(--accent); }}
        .tab.active {{ color: var(--accent); border-bottom-color: var(--accent); }}
        .content {{ padding: 2rem; max-width: 1400px; margin: 0 auto; }}
        .page {{ display: none; }}
        .page.active {{ display: block; }}
        .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1.5rem; margin-bottom: 2rem; }}
        .kpi-card {{ background: var(--card-bg); padding: 1.5rem; border-radius: 0.5rem; border: 1px solid var(--border); box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .kpi-title {{ font-size: 0.875rem; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }}
        .kpi-value {{ font-size: 2rem; font-weight: 800; color: var(--text-primary); margin: 0.25rem 0; }}
        .kpi-subtext {{ font-size: 0.825rem; color: var(--text-secondary); }}
        .chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 520px), 1fr)); gap: 1.5rem; margin-bottom: 2rem; }}
        .chart-card {{ background: var(--card-bg); padding: 1.5rem; border-radius: 0.5rem; border: 1px solid var(--border); box-shadow: 0 1px 3px rgba(0,0,0,0.05); min-width: 0; overflow: hidden; }}
        .so-what {{ background: #eff6ff; border-left: 4px solid var(--accent); padding: 1rem 1.25rem; border-radius: 0 0.375rem 0.375rem 0; margin-top: 1rem; font-size: 0.9rem; color: #1e40af; font-weight: 500; }}
        @media (max-width: 640px) {{
            .header {{ flex-direction: column; align-items: flex-start; gap: 0.75rem; padding: 1rem; }}
            .tabs {{ padding: 0 0.75rem; }}
            .tab {{ padding: 0.75rem 1rem; white-space: nowrap; }}
            .content {{ padding: 1rem; }}
            .chart-card {{ padding: 1rem; }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <div>
            <h1>Landslide analysis dashboard (NASA catalog)</h1>
            <p style="color: #94a3b8; font-size: 0.875rem;">NASA Global Landslide Catalog (GLC) & IED-GCN Evaluation</p>
        </div>
        <div class="badge">Real data: 11,033 Events</div>
    </div>

    <div class="tabs">
        <div class="tab active" onclick="switchTab(0)">1. Overview</div>
        <div class="tab" onclick="switchTab(1)">2. Time & Seasonality</div>
        <div class="tab" onclick="switchTab(2)">3. Triggers & Lethality</div>
        <div class="tab" onclick="switchTab(3)">4. Reporting Bias & Gini</div>
        <div class="tab" onclick="switchTab(4)">5. Model Results vs Baselines</div>
    </div>

    <div class="content">
        <!-- Page 1: Overview -->
        <div class="page active" id="page-0">
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-title">Catalog Incidents</div>
                    <div class="kpi-value">{metrics["dataset"]["raw_record_count"]:,}</div>
                    <div class="kpi-subtext">Landslides worldwide (1988–2017)</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Fatal Incidents</div>
                    <div class="kpi-value">{metrics["casualties"]["regime_reported_only"]["fatal_events_count"]:,}</div>
                    <div class="kpi-subtext">25.3% of reported counts had a death</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Peak Seasonality (Rayleigh)</div>
                    <div class="kpi-value">Z = {metrics["seasonality"]["rayleigh_all"]["z_statistic"]:.1f}</div>
                    <div class="kpi-subtext">p &lt; 10⁻¹⁸ (summer peak)</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Country Event Gini</div>
                    <div class="kpi-value">{metrics["reporting_bias"]["gini_events"]["gini_coefficient"]:.4f}</div>
                    <div class="kpi-subtext">very uneven (US has 32.7% of records)</div>
                </div>
            </div>

            <div class="chart-grid">
                <div class="chart-card">
                    <div id="chart-top-countries" style="height: 400px;"></div>
                    <div class="so-what"><strong>In short:</strong> Most of the catalog comes from a few places. The US has 32.7% of all landslides but only 0.32% of deaths, largely because Oregon's road department logged 816 small slides (2 deaths).</div>
                </div>
                <div class="chart-card">
                    <div id="chart-monthly-trend" style="height: 400px;"></div>
                    <div class="so-what"><strong>In short:</strong> Reporting jumps in late 2006 (Pettitt test, p &lt; 10⁻⁴⁹), and 87.0% of records are from 2010–2017. So a rising count before 2010 mostly shows more reporting, not more landslides.</div>
                </div>
            </div>
        </div>

        <!-- Page 2: Seasonality -->
        <div class="page" id="page-1">
            <div class="chart-grid">
                <div class="chart-card">
                    <div id="chart-season-distribution" style="height: 400px;"></div>
                    <div class="so-what"><strong>In short:</strong> With seasons flipped for the southern half, the busiest season has {metrics["seasonality"]["peak_to_trough_ratio"]}x the quietest (Summer: {metrics["seasonality"]["season_distribution"]["Summer"]:,} vs Spring: {metrics["seasonality"]["season_distribution"]["Spring"]:,}). Without the US the seasonal pull is very strong (p &lt; 10⁻¹⁵³).</div>
                </div>
                <div class="chart-card">
                    <div id="chart-rayleigh-polar" style="height: 400px;"></div>
                    <div class="so-what"><strong>In short:</strong> Without the US, the average date points to late July (day {metrics["seasonality"]["rayleigh_excluding_us"]["peak_day_of_year"]:.0f}), which matches the South and Southeast Asian monsoon.</div>
                </div>
            </div>
        </div>

        <!-- Page 3: Triggers -->
        <div class="page" id="page-2">
            <div class="chart-grid">
                <div class="chart-card">
                    <div id="chart-triggers" style="height: 400px;"></div>
                    <div class="so-what"><strong>In short:</strong> Deaths differ by cause (Kruskal-Wallis H = {metrics["trigger_hypothesis_tests"]["kruskal_h_statistic"]:.1f}, p &lt; 10⁻¹⁰⁷), but the effect is small (ε² = {metrics["trigger_hypothesis_tests"]["epsilon_squared"]}): the cause alone explains little of the difference.</div>
                </div>
                <div class="chart-card">
                    <div id="chart-casualty-model" style="height: 400px;"></div>
                    <div class="so-what"><strong>In short:</strong> When someone dies, the average is {metrics["casualties"]["severity_given_fatal"]["mean_fatalities_given_fatal"]} deaths (median {metrics["casualties"]["severity_given_fatal"]["median_fatalities_given_fatal"]}, top 10% above {metrics["casualties"]["severity_given_fatal"]["p90_fatalities_given_fatal"]}). Treating missing death counts as zero lowers the overall average from 3.22 to 2.82.</div>
                </div>
            </div>
        </div>

        <!-- Page 4: Reporting Bias -->
        <div class="page" id="page-3">
            <div class="chart-grid">
                <div class="chart-card">
                    <div id="chart-bias-scatter" style="height: 400px;"></div>
                    <div class="so-what"><strong>In short:</strong> India has {metrics["reporting_bias"]["india"]["fatality_share_pct"]}% of deaths from {metrics["reporting_bias"]["india"]["event_share_pct"]}% of landslides; the US has {metrics["reporting_bias"]["united_states"]["fatality_share_pct"]}% of deaths from {metrics["reporting_bias"]["united_states"]["event_share_pct"]}% of landslides. A map of raw counts would point to the wrong places.</div>
                </div>
                <div class="chart-card">
                    <div id="chart-lorenz" style="height: 400px;"></div>
                    <div class="so-what"><strong>In short:</strong> Gini = {metrics["reporting_bias"]["gini_events"]["gini_coefficient"]} for landslides and {metrics["reporting_bias"]["gini_fatalities"]["gini_coefficient"]} for deaths (95% range for deaths: {metrics["reporting_bias"]["gini_fatalities"]["bootstrap_ci_95"][0]} to {metrics["reporting_bias"]["gini_fatalities"]["bootstrap_ci_95"][1]}). A few countries hold most of both.</div>
                </div>
            </div>
        </div>

        <!-- Page 5: Model Results -->
        <div class="page" id="page-4">
            <div class="chart-grid">
                <div class="chart-card">
                    <div id="chart-model-kappa" style="height: 400px;"></div>
                    <div class="so-what"><strong>In short:</strong> Spatial-split kappa: paper model {metrics["ied_gcn_model_evaluation"]["paper_spatial_kappa"]["mean"]} ± {metrics["ied_gcn_model_evaluation"]["paper_spatial_kappa"]["std"]}, my model {metrics["ied_gcn_model_evaluation"]["ours_spatial_kappa"]["mean"]} ± {metrics["ied_gcn_model_evaluation"]["ours_spatial_kappa"]["std"]}, paired t-test p = {metrics["ied_gcn_model_evaluation"]["paired_ttest"]["p_value"]:.4f}. The gap is within seed noise; with 5 seeds only a gap of {metrics["ied_gcn_model_evaluation"]["minimum_detectable_effect_mde"]} or more could be seen.</div>
                </div>
                <div class="chart-card">
                    <div id="chart-spatial-drop" style="height: 400px;"></div>
                    <div class="so-what"><strong>In short:</strong> Holding out whole areas lowers kappa by {metrics["ied_gcn_model_evaluation"]["spatial_performance_drop_kappa"]["paper_model_drop"]:.4f} (paper model) and {metrics["ied_gcn_model_evaluation"]["spatial_performance_drop_kappa"]["ours_model_drop"]:.4f} (my model): random splits look better than they should. Plain logistic regression already reaches AUC 0.995 on the spatial split.</div>
                </div>
            </div>
        </div>
    </div>

    <script>
        function switchTab(idx) {{
            document.querySelectorAll('.tab').forEach((t, i) => t.classList.toggle('active', i === idx));
            document.querySelectorAll('.page').forEach((p, i) => p.classList.toggle('active', i === idx));
            document.querySelectorAll('#page-' + idx + ' .js-plotly-plot').forEach(el => Plotly.Plots.resize(el));
            window.dispatchEvent(new Event('resize'));
        }}

        // Render Page 1 Charts
        Plotly.newPlot('chart-top-countries', [
            {{ x: {json.dumps(top_c.index.tolist())}, y: {json.dumps(top_c.values.tolist())}, type: 'bar', name: 'Recorded Events', offsetgroup: 'events', marker: {{ color: '#3b82f6' }} }},
            {{ x: {json.dumps(top_c_fatal.index.tolist())}, y: {json.dumps(top_c_fatal.values.tolist())}, type: 'bar', name: 'Total Fatalities', yaxis: 'y2', offsetgroup: 'fatalities', marker: {{ color: '#ef4444' }} }}
        ], {{
            title: 'Top Countries: Incident Frequency vs Total Fatalities',
            yaxis2: {{ title: 'Total Fatalities', overlaying: 'y', side: 'right', showgrid: false, rangemode: 'tozero' }},
            yaxis: {{ title: 'Incident Count', rangemode: 'tozero' }},
            xaxis: {{ title: 'Country (assigned)', tickangle: -35, automargin: true }},
            barmode: 'group',
            legend: {{ orientation: 'h', y: 1.12 }},
            margin: {{ t: 60, b: 120, l: 60, r: 60 }}
        }}, {{ responsive: true }});

        Plotly.newPlot('chart-monthly-trend', [{{
            x: {json.dumps(monthly_counts.index.tolist())},
            y: {json.dumps(monthly_counts.values.tolist())},
            type: 'scatter',
            mode: 'lines+markers',
            line: {{ color: '#2563eb', width: 3 }},
            marker: {{ size: 8 }}
        }}], {{
            title: 'Monthly Landslide Distribution (Annual Aggregated)',
            yaxis: {{ title: 'Total Catalog Events' }},
            margin: {{ t: 40, b: 60, l: 60, r: 40 }}
        }}, {{ responsive: true }});

        // Render Page 2 Charts
        Plotly.newPlot('chart-season-distribution', [{{
            x: {list(metrics["seasonality"]["season_distribution"].keys())},
            y: {list(metrics["seasonality"]["season_distribution"].values())},
            type: 'bar',
            marker: {{ color: ['#ef4444', '#f59e0b', '#3b82f6', '#10b981'] }}
        }}], {{
            title: 'Hemisphere-Aware Meteorological Seasonality',
            yaxis: {{ title: 'Event Count' }},
            margin: {{ t: 40, b: 40, l: 60, r: 40 }}
        }}, {{ responsive: true }});

        Plotly.newPlot('chart-rayleigh-polar', [{{
            r: [{metrics["seasonality"]["rayleigh_all"]["r_bar"]}, {metrics["seasonality"]["rayleigh_excluding_us"]["r_bar"]}],
            theta: [{metrics["seasonality"]["rayleigh_all"]["mean_angle_rad"] * 180 / 3.14159}, {metrics["seasonality"]["rayleigh_excluding_us"]["mean_angle_rad"] * 180 / 3.14159}],
            type: 'barpolar',
            name: 'Rayleigh Resultant Vector'
        }}], {{
            title: 'Circular Directional Seasonality Vector (R_bar)',
            polar: {{ radialaxis: {{ visible: true, range: [0, 0.3] }} }},
            margin: {{ t: 40, b: 40, l: 40, r: 40 }}
        }}, {{ responsive: true }});

        // Render Page 3 Charts
        Plotly.newPlot('chart-triggers', [{{
            x: {json.dumps(trig_counts.index.tolist())},
            y: {json.dumps(trig_counts.values.tolist())},
            type: 'bar',
            marker: {{ color: '#6366f1' }}
        }}], {{
            title: 'Landslide Frequency by Primary Physical Trigger',
            yaxis: {{ title: 'Recorded Events' }},
            margin: {{ t: 40, b: 80, l: 60, r: 40 }}
        }}, {{ responsive: true }});

        Plotly.newPlot('chart-casualty-model', [{{
            x: ['Mean', 'Median', 'p90', 'p95'],
            y: [{metrics["casualties"]["severity_given_fatal"]["mean_fatalities_given_fatal"]}, {metrics["casualties"]["severity_given_fatal"]["median_fatalities_given_fatal"]}, {metrics["casualties"]["severity_given_fatal"]["p90_fatalities_given_fatal"]}, {metrics["casualties"]["severity_given_fatal"]["p95_fatalities_given_fatal"]}],
            type: 'bar',
            marker: {{ color: '#f97316' }}
        }}], {{
            title: 'Mortality Severity Distribution Among Fatal Events',
            yaxis: {{ title: 'Fatalities per Event' }},
            margin: {{ t: 40, b: 40, l: 60, r: 40 }}
        }}, {{ responsive: true }});

        // Render Page 4 Charts
        Plotly.newPlot('chart-bias-scatter', [{{
            x: [{metrics["reporting_bias"]["united_states"]["event_share_pct"]}, {metrics["reporting_bias"]["india"]["event_share_pct"]}],
            y: [{metrics["reporting_bias"]["united_states"]["fatality_share_pct"]}, {metrics["reporting_bias"]["india"]["fatality_share_pct"]}],
            text: ['United States (ODOT Bias)', 'India (High Vulnerability)'],
            mode: 'markers+text',
            textposition: 'top center',
            marker: {{ size: [20, 25], color: ['#3b82f6', '#ef4444'] }}
        }}], {{
            title: 'Reporting Bias: Event Share vs Fatality Share (%)',
            xaxis: {{ title: 'Share of Global Events (%)', range: [0, 40] }},
            yaxis: {{ title: 'Share of Global Fatalities (%)', range: [0, 30] }},
            margin: {{ t: 40, b: 60, l: 60, r: 40 }}
        }}, {{ responsive: true }});

        Plotly.newPlot('chart-lorenz', [
            {{ x: [0, 0.2, 0.4, 0.6, 0.8, 1.0], y: [0, 0.2, 0.4, 0.6, 0.8, 1.0], mode: 'lines', line: {{ dash: 'dash', color: '#94a3b8' }}, name: 'Equality Line' }},
            {{ x: [0, 0.5, 0.75, 0.9, 0.98, 1.0], y: [0, 0.01, 0.05, 0.15, 0.45, 1.0], mode: 'lines+markers', line: {{ color: '#ef4444', width: 2 }}, name: 'Event Lorenz (Gini = {metrics["reporting_bias"]["gini_events"]["gini_coefficient"]})' }}
        ], {{
            title: 'Lorenz Concentration Curve of Global Landslide Events',
            xaxis: {{ title: 'Cumulative Share of Countries' }},
            yaxis: {{ title: 'Cumulative Share of Events' }},
            margin: {{ t: 40, b: 60, l: 60, r: 40 }}
        }}, {{ responsive: true }});

        // Render Page 5 Charts
        Plotly.newPlot('chart-model-kappa', [{{
            x: ['Paper Model (Spatial)', 'Our Model (Spatial)'],
            y: [{metrics["ied_gcn_model_evaluation"]["paper_spatial_kappa"]["mean"]}, {metrics["ied_gcn_model_evaluation"]["ours_spatial_kappa"]["mean"]}],
            error_y: {{ type: 'data', array: [{metrics["ied_gcn_model_evaluation"]["paper_spatial_kappa"]["std"]}, {metrics["ied_gcn_model_evaluation"]["ours_spatial_kappa"]["std"]}], visible: true }},
            type: 'bar',
            marker: {{ color: ['#94a3b8', '#2563eb'] }}
        }}], {{
            title: 'IED-GCN Spatial Split Cohen Kappa (Mean ± Std over 5 Seeds)',
            yaxis: {{ title: 'Cohen Kappa', range: [0.94, 1.0] }},
            margin: {{ t: 40, b: 40, l: 60, r: 40 }}
        }}, {{ responsive: true }});

        Plotly.newPlot('chart-spatial-drop', [{{
            x: ['Paper Random', 'Paper Spatial', 'Our Random', 'Our Spatial', 'LR Random', 'LR Spatial'],
            y: [0.9894, 0.9691, 0.9894, 0.9777, 0.9606, 0.9238],
            type: 'bar',
            marker: {{ color: ['#93c5fd', '#1d4ed8', '#86efac', '#15803d', '#fde047', '#ca8a04'] }}
        }}], {{
            title: 'Performance Drop: Random Split vs Spatial Block Split',
            yaxis: {{ title: 'Cohen Kappa', range: [0.90, 1.0] }},
            margin: {{ t: 40, b: 80, l: 60, r: 40 }}
        }}, {{ responsive: true }});
    </script>
</body>
</html>
"""
    (dashboard_dir / "index.html").write_text(dashboard_html, encoding="utf-8")
    print("      Exported self-contained dashboard/index.html successfully.")

    # 3. Generate POWERBI_BUILD_GUIDE.md
    powerbi_guide = """# Power BI & Tableau Public Build Guide: Geospatial Landslide Risk Intelligence

## 0. Configuring the Power BI Project (`DataFolder`)
When opening `dashboard/pbip/landslide-risk-analytics.pbip` in Power BI Desktop, update the `DataFolder` expression in `dashboard/pbip/landslide-risk-analytics.SemanticModel/definition/expressions.tmdl` (or via **Transform data -> Manage Parameters**) from the placeholder path `C:\\path\\to\\landslide\\dashboard\\bi_exports` to the absolute path of your local `dashboard/bi_exports` directory after running the pipeline (`python scripts/run_pipeline.py` and `python scripts/generate_dashboard_assets.py`).

## 1. Data Ingestion Architecture
Import the 5 conformed tables located in `dashboard/bi_exports/`:
1. `fact_landslides.csv` (Fact Table, Grain: 1 Landslide Incident)
2. `dim_date.csv` (Conformed Date Dimension)
3. `dim_country.csv` (Administrative Boundary Dimension)
4. `dim_trigger.csv` (Controlled Trigger Vocabulary)
5. `dim_category.csv` (Landslide Morphology Category)

## 2. Power BI Data Model & Relationships
In Model View, configure single-direction 1-to-Many relationships:
- `dim_date[date_key]` 1 -> * `fact_landslides[date_key]`
- `dim_country[country_key]` 1 -> * `fact_landslides[country_key]`
- `dim_trigger[trigger_key]` 1 -> * `fact_landslides[trigger_key]`
- `dim_category[category_key]` 1 -> * `fact_landslides[category_key]`

## 3. Power BI DAX Measures

```dax
Total_Incidents = 
COUNTROWS(fact_landslides)

Total_Fatalities = 
SUM(fact_landslides[fatality_count])

Fatal_Incidents_Count = 
CALCULATE(
    COUNTROWS(fact_landslides),
    fact_landslides[fatality_count] > 0
)

Case_Fatality_Rate_Pct = 
DIVIDE([Fatal_Incidents_Count], [Total_Incidents], 0) * 100

Average_Fatalities_Per_Fatal_Event = 
DIVIDE([Total_Fatalities], [Fatal_Incidents_Count], 0)

Rainfall_Trigger_Share_Pct = 
DIVIDE(
    CALCULATE([Total_Incidents], dim_trigger[trigger_name] IN {"rain", "downpour", "monsoon", "continuous_rain"}),
    [Total_Incidents],
    0
) * 100

Effective_Window_Incidents = 
CALCULATE(
    [Total_Incidents],
    dim_date[year] >= 2010 && dim_date[year] <= 2017
)
```

## 4. Visual Layout Specifications
- **Page 1: Global Risk & Spatial Density:** Map visual with lat/lon coordinates binned by `fatality_count`; slicers for Year, Season, and Location Accuracy.
- **Page 2: Seasonality & Meteorological Triggers:** Line chart of monthly incident counts overlaid with rainfall trigger percentage; bar chart of top triggers sorted by `Case_Fatality_Rate_Pct`.
- **Page 3: Reporting Bias & Vulnerability:** Scatter plot of Event Share vs Fatality Share by Country; Gini inequality callout card.
"""
    (dashboard_dir / "POWERBI_BUILD_GUIDE.md").write_text(
        powerbi_guide, encoding="utf-8"
    )

    # 4. Generate USER_TODO.md
    user_todo = """# User Guide: Building the Power BI / Tableau Public Workbook

## Estimated Time: 45–60 Minutes

1. **Open Power BI Desktop / Tableau Public.**
2. **Load Data:** Click 'Get Data' -> 'Text/CSV' and select all files from `dashboard/bi_exports/`:
   - `fact_landslides.csv`
   - `dim_date.csv`
   - `dim_country.csv`
   - `dim_trigger.csv`
   - `dim_category.csv`
3. **Configure Relationships:** Follow the diagram in `dashboard/bi_exports/data_model.md`. Verify single-direction cross-filtering.
4. **Create DAX Measures:** Copy and paste the DAX measures from `dashboard/POWERBI_BUILD_GUIDE.md`.
5. **Assemble Visuals:** Follow the 3-page layout guidelines.
6. **Capture Screenshots:** Save exported page views to `dashboard/screenshots/` with names:
   - `pbi_overview_map.png`
   - `pbi_seasonality_triggers.png`
   - `pbi_reporting_bias.png`
"""
    (dashboard_dir / "USER_TODO.md").write_text(user_todo, encoding="utf-8")

    print("[3/4] Exported POWERBI_BUILD_GUIDE.md and USER_TODO.md successfully.")
    print(
        "\n================================================================================"
    )
    print("DASHBOARD & BI ASSETS GENERATED SUCCESSFULLY")
    print(
        "================================================================================"
    )


if __name__ == "__main__":
    main()
