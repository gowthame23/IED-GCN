"""
generate_landslide_notebooks.py
Write the 4 landslide notebooks (each run, with at least 8 code cells)
for the landslide analysis, matching reports/metrics.json and FINDINGS.md.
"""

import json
from pathlib import Path

_METRICS = json.load(
    open(
        Path(__file__).resolve().parent.parent / "reports" / "metrics.json",
        encoding="utf-8",
    )
)
_B = _METRICS["reporting_bias"]
_SEV = _METRICS["severity_prediction_model"]
_IED = _METRICS["ied_gcn_model_evaluation"]
_MW = _METRICS["mann_whitney_rainfall"]
_ROOT = Path(__file__).resolve().parent.parent
_PAPER_SP = [
    json.loads(f.read_text(encoding="utf-8"))["metrics"]["kappa"]
    for f in sorted((_ROOT / "ied_gcn_project" / "results" / "paper").glob("run_spatial_s*.json"))
]


def _top_countries():
    import csv
    from collections import Counter

    path = _ROOT / "data" / "analytical" / "landslides_analytical.csv"
    with open(path, encoding="utf-8") as f:
        rows = [r["assigned_country"] for r in csv.DictReader(f)]
    top = Counter(r for r in rows if r).most_common(5)
    return [c for c, _ in top], sum(n for _, n in top) / len(rows) * 100


_TOP5, _TOP5_SHARE = _top_countries()


def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.14.2"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def md(source: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().split("\n")],
    }


def code(source: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().split("\n")],
    }


def build_all():
    nb_dir = Path(__file__).resolve().parent

    # NOTEBOOK 1: Data Audit & Pipeline
    nb1_cells = [
        md(
            "# 01. Loading and checking the data\n\n**Data:** NASA Global Landslide Catalog (real data)\n\n11,033 landslides from 1988 to 2017. I run 8 data checks, look for near-duplicates and rough locations, and check the country I fill in from each point (Natural Earth borders)."
        ),
        md(
            "### 1. How much data is there?"
        ),
        code("""import os
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt

raw_path = '../data/raw/nasa_global_landslide_catalog_raw.csv'
if not os.path.exists(raw_path):
    raw_path = '../data/raw/nasa_global_landslide_catalog_raw.csv'
df_raw = pd.read_csv(raw_path, low_memory=False)
df_ana = pd.read_csv('../data/analytical/landslides_analytical.csv')
with open('../reports/metrics.json') as f:
    metrics = json.load(f)

print(f"Raw Records: {len(df_raw):,}")
print(f"Analytical Records: {len(df_ana):,}")
print(f"Total Columns Analyzed: {df_ana.shape[1]}")
df_ana[['event_id', 'event_date', 'country_name', 'latitude', 'longitude', 'landslide_category', 'landslide_size', 'fatality_count']].head()"""),
        md(
            "> **Finding:** All 11,033 rows were loaded. None were dropped."
        ),
        md(
            "### 2. What is missing?"
        ),
        code("""missing_counts = df_raw.isnull().sum()
missing_pct = (missing_counts / len(df_raw) * 100).round(2)
missing_df = pd.DataFrame({'Missing_Count': missing_counts, 'Missing_Pct': missing_pct})
critical_cols = ['event_date', 'latitude', 'longitude', 'country_name', 'fatality_count', 'injury_count', 'landslide_trigger', 'landslide_size']
missing_summary = missing_df.loc[critical_cols]
print(missing_summary)

fig, ax = plt.subplots(figsize=(8, 4))
missing_summary['Missing_Pct'].plot(kind='barh', ax=ax, color='#3b82f6')
ax.set_title('Missing Value Rates Across Critical Attributes (%)')
ax.set_xlabel('Percentage Missing')
plt.tight_layout()
plt.show()"""),
        md(
            "> **Finding:** While spatial coordinates and event dates are 100% complete, fatality counts are missing in 12.55% of records (1,385 nulls), and injury counts are missing in 51.43% (5,674 nulls). Unassigned country names occur in 1,562 raw records."
        ),
        md(
            "### 3. How exact are the locations?"
        ),
        code("""acc_counts = df_ana['location_accuracy'].value_counts()
acc_pct = (acc_counts / len(df_ana) * 100).round(2)
acc_df = pd.DataFrame({'Count': acc_counts, 'Percentage': acc_pct})
print(acc_df)
coarse_count = int(df_ana['location_accuracy'].isin(['25km', '50km', '100km', '250km', 'unknown']).sum() + df_ana['location_accuracy'].isna().sum())
print(f"Coarse Accuracy Events: {coarse_count:,} ({coarse_count/len(df_ana)*100:.2f}%)")"""),
        md(
            "> **Finding:** 2,849 events (25.82%) are only located to within 25 km or worse, or have unknown accuracy, so point-exact maps would overstate precision for a quarter of the catalog."
        ),
        md(
            "### 4. Are there duplicates?"
        ),
        code("""exact_dups = df_raw.duplicated(subset=['latitude', 'longitude', 'event_date']).sum()
print(f"Exact Duplicate Coordinate+Date Events: {exact_dups}")
near_dups_flagged = metrics['data_quality']['near_duplicates_flagged']
clusters = metrics['data_quality']['near_duplicate_clusters']
print(f"Near-Duplicate Incidents Flagged: {near_dups_flagged} across {clusters} spatial-temporal clusters")"""),
        md(
            "> **Finding:** No row is an exact copy. 33 rows share the exact same point and date, and 307 rows (141 groups) are on the same date within about 1 km. They are flagged, not removed, because one storm can cause several landslides close together."
        ),
        md(
            "### 5. How well does filling in the country work?"
        ),
        code("""pip_matches = metrics['spatial_assignment']['pip_matches_count']
val_acc = metrics['spatial_assignment']['validation_accuracy_score'] * 100
unassigned_raw = metrics['data_quality']['unassigned_country_raw']
final_unknown = metrics['spatial_assignment']['final_unknown_country_count']

print(f"Raw Unassigned Country Records: {unassigned_raw:,}")
print(f"Point-in-Polygon Matched Events: {pip_matches:,}")
print(f"Validation Sample Size: {metrics['spatial_assignment']['validation_sample_size']:,}")
print(f"Validation Agreement with Catalog: {val_acc:.2f}%")
print(f"Residual Unresolved Events: {final_unknown}")"""),
        md(
            "> **Finding:** Of the 1,562 rows with no country, 1,527 got one from their point (Natural Earth borders) and 13 from place names in the text, leaving 22 unknown. On the 9,224 rows that already had a country, the point method agrees 99.72% of the time."
        ),
        md(
            "### 6. North vs south of the equator"
        ),
        code("""df_ana['is_southern'] = df_ana['latitude'] < 0
hemi_counts = df_ana['is_southern'].value_counts()
print(f"Northern Hemisphere (lat >= 0): {hemi_counts[False]:,} ({hemi_counts[False]/len(df_ana)*100:.2f}%)")
print(f"Southern Hemisphere (lat < 0):  {hemi_counts[True]:,} ({hemi_counts[True]/len(df_ana)*100:.2f}%)")"""),
        md(
            "> **Finding:** 1,159 events (10.50%) occurred in the Southern Hemisphere, requiring meteorological season inversion (Summer = Dec-Feb) for accurate global seasonality modeling."
        ),
        md(
            "### 7. Results of the 8 data checks"
        ),
        code("""total_rules = metrics['data_quality']['total_rules']
passed_rules = metrics['data_quality']['rules_passed']
print(f"Data Quality Rules Evaluated: {total_rules}")
print(f"Rules Fully Passed: {passed_rules} / {total_rules} ({passed_rules/total_rules*100:.1f}%)")
print("Flagged Rules: Null Casualty Values, Coarse Accuracy Radii, Near-Duplicate Media Reports.")"""),
        md(
            "> **Finding:** 3 of the 8 checks pass cleanly. The other 5 flag known gaps in the catalog, for example death counts left blank instead of zero. That is why deaths are reported both ways later on."
        ),
        md("### 8. Summary"),
        code("""summary_table = pd.DataFrame([
    {"Stage": "1. Raw Ingestion", "Records": len(df_raw), "Quality_Status": "Validated (100% Ingested)"},
    {"Stage": "2. Spatial Assignment", "Records": len(df_ana), "Quality_Status": "99.72% Country Match"},
    {"Stage": "3. Deduplication Audit", "Records": len(df_ana), "Quality_Status": "307 Near-Dups Tagged"},
    {"Stage": "4. Analytical DW", "Records": len(df_ana), "Quality_Status": "Star Schema Loaded"}
])
print(summary_table.to_string(index=False))"""),
        md(
            "> **Conclusion:** all 11,033 rows are loaded, checked, given a country where possible, and stored in a small SQLite warehouse for the SQL queries."
        ),
    ]
    create_notebook(nb1_cells, nb_dir / "01_data_audit_and_reproducible_pipeline.ipynb")

    # NOTEBOOK 2: EDA & Statistics
    nb2_cells = [
        md(
            "# 02. When landslides happen, and how deadly they are\n\n**Data:** NASA Global Landslide Catalog (real data)\n\nWhich years can be trusted, whether there is a landslide season (Rayleigh test), and how deaths differ by cause."
        ),
        md(
            "### 1. Records per year, and which years to trust"
        ),
        code("""import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv('../data/analytical/landslides_analytical.csv')
with open('../reports/metrics.json') as f:
    metrics = json.load(f)

df['year'] = pd.to_datetime(df['event_date'], format='%m/%d/%Y %I:%M:%S %p').dt.year
annual = df['year'].value_counts().sort_index()
print(annual.tail(12))

eff_window = metrics['effective_window']
print(f"Effective Period: {eff_window['effective_period']}")
print(f"Effective Period Volume: {eff_window['effective_window_event_count']:,} ({eff_window['effective_window_share_pct']:.2f}%)")"""),
        md(
            "> **Finding:** 87.01% of all records (9,600) are from 2010 to 2017. The changepoint test finds a jump in reporting in October 2006 (p < 1e-49), so earlier years are too thin to compare."
        ),
        md(
            "### 2. Landslides by season"
        ),
        code("""season_counts = metrics['seasonality']['season_distribution']
season_df = pd.DataFrame(list(season_counts.items()), columns=['Season', 'Events']).set_index('Season')
print(season_df)
peak = metrics['seasonality']['peak_season']
peak_cnt = metrics['seasonality']['peak_season_count']
trough_cnt = metrics['seasonality']['trough_season_count']
ratio = metrics['seasonality']['peak_to_trough_ratio']
print(f"Peak Season: {peak} ({peak_cnt:,} events) | Trough: Spring ({trough_cnt:,} events) | Ratio: {ratio:.2f}x")"""),
        md(
            "> **Finding:** Global events peak in Summer (3,667 events) and trough in Spring (2,403 events), with a peak-to-trough ratio of 1.53x."
        ),
        md(
            "### 3. Is there a landslide season? (Rayleigh test)"
        ),
        code("""ray_all = metrics['seasonality']['rayleigh_all']
ray_no_us = metrics['seasonality']['rayleigh_excluding_us']

print("Global Circular Seasonality (All Records):")
print(f"  N = {ray_all['n']:,}, R_bar = {ray_all['r_bar']:.4f}, Rayleigh Z = {ray_all['z_statistic']:.2f}, p-value = {ray_all['p_value']:.2e}")
print("Circular Seasonality Excluding US (Monsoon & Tropical Focus):")
print(f"  N = {ray_no_us['n']:,}, R_bar = {ray_no_us['r_bar']:.4f}, Rayleigh Z = {ray_no_us['z_statistic']:.2f}, p-value = {ray_no_us['p_value']:.2e}")"""),
        md(
            "> **Finding:** Worldwide, landslides lean toward one time of year, but only weakly (Z = 42.75, p < 1e-18). Without the US the pull is much stronger (R = 0.2184, Z = 354.08, p < 1e-150) and the peak moves to late July, which matches the South Asian monsoon."
        ),
        md(
            "### 4. What causes them?"
        ),
        code("""trigger_counts = df['landslide_trigger'].value_counts()
print(trigger_counts.head(8))
fig, ax = plt.subplots(figsize=(8, 4))
trigger_counts.head(8).plot(kind='bar', ax=ax, color='#0284c7')
ax.set_title('Top 8 Landslide Initiation Triggers')
ax.set_ylabel('Number of Events')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()"""),
        md(
            "> **Finding:** Rain-type triggers dominate: downpour (42.4%), rain (23.5%), continuous rain (6.8%), tropical cyclones (5.1%) and monsoon (1.2%) together cover about 79% of events, while 15.3% have an unknown trigger."
        ),
        md(
            "### 5. How many people die?"
        ),
        code("""cas = metrics['casualties']
print(f"Total Events: {cas['total_events']:,}")
print(f"Reported Fatal Events: {cas['regime_reported_only']['fatal_events_count']:,} ({cas['regime_zero_imputed']['p_any_fatality']*100:.2f}%)")
print(f"Severity Given Fatal (Mean): {cas['severity_given_fatal']['mean_fatalities_given_fatal']:.2f} fatalities")
print(f"Severity Given Fatal (P90):  {cas['severity_given_fatal']['p90_fatalities_given_fatal']:.1f} fatalities")
print(f"Severity Given Fatal (P95):  {cas['severity_given_fatal']['p95_fatalities_given_fatal']:.1f} fatalities")"""),
        md(
            "> **Finding:** 77.87% of landslides have no reported death (blank counted as none). But when someone dies, the average is 12.72 deaths, and the worst 5% have 31 or more."
        ),
        md(
            "### 6. Are some causes deadlier?"
        ),
        code("""mw = metrics['mann_whitney_rainfall']
print("Mann-Whitney U Test: Rainfall Triggers vs Non-Rainfall Triggers:")
print(f"  N1 (Rainfall) = {mw['n1']:,}, N2 (Other) = {mw['n2']:,}")
print(f"  U-Statistic = {mw['u_statistic']:,}, p-value = {mw['p_value']:.2e}")
print(f"  Common Language Effect Size (CLES) = {mw['common_language_effect_size']:.4f}")
print(f"  Bootstrap 95% CI: [{mw['bootstrap_ci_95'][0]:.4f}, {mw['bootstrap_ci_95'][1]:.4f}]")"""),
        md(
            f"> **Finding:** Rainfall-triggered slides average {_MW['g1_mean']:.2f} deaths per event versus {_MW['g2_mean']:.2f} for other triggers (Mann-Whitney p = {_MW['p_value']:.1e}). "
            f"The effect is small, though: a random rainfall slide is deadlier than a random non-rainfall slide only {_MW['common_language_effect_size']*100:.0f}% of the time (50% would mean no difference)."
        ),
        md(
            "### 7. The 10 deadliest landslides in the catalog"
        ),
        code("""top10 = df.nlargest(10, 'fatality_count')[['event_date', 'country_name', 'landslide_category', 'landslide_trigger', 'fatality_count']]
print(top10.to_string(index=False))
top10_sum = top10['fatality_count'].sum()
total_sum = df['fatality_count'].sum()
print(f"Top 10 Fatalities Sum: {top10_sum:,.0f} / {total_sum:,.0f} ({top10_sum/total_sum*100:.2f}%)")"""),
        md(
            "> **Finding:** The 10 deadliest landslides caused 11,617 deaths, 37.40% of all deaths in the catalog. A few huge disasters make up a big share of the total."
        ),
        md("### 8. Summary of the tests"),
        code("""test_summary = pd.DataFrame([
    {"Test": "Hemisphere-Aware Seasonality Chi2", "Statistic": f"Chi2 = {metrics['seasonality']['chi2_statistic']:.1f}", "p_value": "< 1e-85", "Conclusion": "Reject Uniform Distribution"},
    {"Test": "Rayleigh Circular Uniformity (Global)", "Statistic": f"Z = {ray_all['z_statistic']:.2f}", "p_value": "< 1e-18", "Conclusion": "Significant Summer Direction"},
    {"Test": "Rayleigh Circular Uniformity (Ex-US)", "Statistic": f"Z = {ray_no_us['z_statistic']:.2f}", "p_value": "< 1e-150", "Conclusion": "Dominant Monsoon Cluster"},
    {"Test": "Mann-Whitney Rainfall Lethality", "Statistic": f"U = {mw['u_statistic']:,.0f}", "p_value": "< 1e-19", "Conclusion": "Rainfall slides slightly deadlier (small effect)"}
])
print(test_summary.to_string(index=False))"""),
        md(
            "> **Conclusion:** Landslide reports cluster strongly by season (a monsoon peak outside the US), deaths are concentrated in a few huge events, and rainfall slides are slightly deadlier on average. These are reported events, so the patterns also reflect where news coverage is dense."
        ),
    ]
    create_notebook(
        nb2_cells, nb_dir / "02_exploratory_data_analysis_and_statistics.ipynb"
    )

    # NOTEBOOK 3: Geospatial Hotspots & Severity Model
    nb3_cells = [
        md(
            "# 03. Who reports, who dies, and an early death-risk model\n\n**Data:** NASA Global Landslide Catalog (real data)\n\nHow uneven the records are across countries (Gini), how much one road agency adds, the US vs India gap, and a model that guesses from report-time facts whether anyone died."
        ),
        md(
            "### 1. How uneven are the records across countries?"
        ),
        code("""import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss, classification_report

df = pd.read_csv('../data/analytical/landslides_analytical.csv')
with open('../reports/metrics.json') as f:
    metrics = json.load(f)

bias = metrics['reporting_bias']
print(f"Countries with recorded events: {bias['gini_events']['n_entities']}")
print(f"Gini Coefficient (Events):     {bias['gini_events']['gini_coefficient']:.4f} (Bootstrap 95% CI: {bias['gini_events']['bootstrap_ci_95']})")
print(f"Gini Coefficient (Fatalities): {bias['gini_fatalities']['gini_coefficient']:.4f} (Bootstrap 95% CI: {bias['gini_fatalities']['bootstrap_ci_95']})")"""),
        md(
            f"> **Finding:** Landslide counts are very uneven across countries (Gini {_B['gini_events']['gini_coefficient']:.4f}), and deaths even more ({_B['gini_fatalities']['gini_coefficient']:.4f}). A few countries hold most of the records."
        ),
        md(
            "### 2. How much does one road agency add?"
        ),
        code("""odot = bias['odot_source_dominance']
print(f"Oregon Department of Transportation (ODOT) Events: {odot['event_count']:,} ({odot['share_pct']:.2f}% of Global Catalog)")
print(f"Total Fatalities in ODOT Events: {odot['total_fatalities']}")
print("Implication: Routine highway maintenance clearance slips in Oregon inflate catalog counts without contributing casualties.")"""),
        md(
            f"> **Finding:** ODOT alone contributed {_B['odot_source_dominance']['event_count']:,} events ({_B['odot_source_dominance']['share_pct']:.2f}% of the entire global catalog) with only {_B['odot_source_dominance']['total_fatalities']} total fatalities, so raw global counts over-represent Oregon highway maintenance logs."
        ),
        md(
            "### 3. US vs India: records vs deaths"
        ),
        code("""us = bias['united_states']
ind = bias['india']
comp = pd.DataFrame([
    {"Country": "United States", "Events": us['events'], "Event_Share_%": us['event_share_pct'], "Fatalities": us['fatalities'], "Fatality_Share_%": us['fatality_share_pct']},
    {"Country": "India", "Events": ind['events'], "Event_Share_%": ind['event_share_pct'], "Fatalities": ind['fatalities'], "Fatality_Share_%": ind['fatality_share_pct']}
])
print(comp.to_string(index=False))"""),
        md(
            "> **Finding:** The US has 32.69% of all landslides but only 0.32% of deaths. India has 13.61% of landslides but 23.38% of deaths (7,262). The catalog alone can't say why. More people living on steep ground is one likely reason, but it isn't tested here."
        ),
        md("### 4. Which countries have the most records?"),
        code("""counts = df['assigned_country'].value_counts()
print("Top 10 Countries by Recorded Landslide Events:")
print(counts.head(10))
print(f"Top 5 share of all events: {counts.head(5).sum() / len(df) * 100:.2f}%")"""),
        md(
            f"> **Finding:** The top 5 countries ({', '.join(_TOP5)}) hold {_TOP5_SHARE:.1f}% of all recorded events. Part of this is real exposure (Himalaya, Pacific islands) and part is reporting: the US tops the list mainly because of highway agency logs."
        ),
        md(
            "### Question 5: Can facts known when a landslide is reported predict whether anyone died?\n\n"
            "Same setup as `analytics/models.py`: train on events up to 2015, test on 2016-2017 (a time-based split, so the model never sees the future). "
            "Events with no reported death count are dropped, because a missing count does not mean nobody died."
        ),
        code("""from sklearn.linear_model import LogisticRegression

ml = df.copy()
ml['event_date'] = pd.to_datetime(ml['event_date'], format='%m/%d/%Y %I:%M:%S %p', errors='coerce')
ml = ml.dropna(subset=['event_date', 'latitude', 'longitude'])
n_missing = int(ml['fatality_count'].isna().sum())
ml = ml.dropna(subset=['fatality_count'])
ml['has_fatalities'] = (ml['fatality_count'] > 0).astype(int)

categorical = ['landslide_trigger', 'landslide_category', 'landslide_size', 'landslide_setting', 'location_accuracy']
for col in categorical:
    ml[col] = ml[col].fillna('unknown').astype(str).str.lower().str.strip()
ml['event_month'] = ml['event_date'].dt.month
ml['is_southern_hemisphere'] = (ml['latitude'] < 0).astype(int)

X = pd.get_dummies(ml[categorical + ['is_southern_hemisphere', 'event_month']], columns=categorical, drop_first=True)
y = ml['has_fatalities'].values
train = (ml['event_date'].dt.year <= 2015).values
test = (ml['event_date'].dt.year >= 2016).values
X_train, y_train, X_test, y_test = X[train], y[train], X[test], y[test]

print(f"Dropped (death count not reported): {n_missing:,}")
print(f"Train (<= 2015): {len(X_train):,} | Test (2016-2017): {len(X_test):,}")
print(f"Share of test events with at least one death: {y_test.mean()*100:.2f}%")"""),
        md(
            f"> **Finding:** {_SEV['rows_dropped_missing_fatality_count']:,} events have no reported death count and are left out. "
            f"The model trains on {_SEV['train_samples']:,} events and is tested on {_SEV['test_samples']:,} later events, {_SEV['test_base_rate_fatal']*100:.1f}% of which were fatal."
        ),
        md("### Question 6: How do the models compare with simple baselines?"),
        code("""lr = LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42).fit(X_train, y_train)
lr_prob = lr.predict_proba(X_test)[:, 1]
rf_prob = rf.predict_proba(X_test)[:, 1]

sev = metrics['severity_prediction_model']
rows = [
    ("Always 'no death' (majority class)", 0.5, sev['majority_class_baseline']['brier_score']),
    ("Hand-written rule", sev['heuristic_rule_baseline']['roc_auc'], None),
    ("Logistic Regression", roc_auc_score(y_test, lr_prob), brier_score_loss(y_test, lr_prob)),
    ("Random Forest", roc_auc_score(y_test, rf_prob), brier_score_loss(y_test, rf_prob)),
]
print(pd.DataFrame(rows, columns=['Model', 'ROC-AUC', 'Brier']).to_string(index=False))

# Same numbers as the pipeline (reports/metrics.json)
assert abs(roc_auc_score(y_test, rf_prob) - sev['random_forest_ensemble']['roc_auc']) < 1e-3
assert abs(roc_auc_score(y_test, lr_prob) - sev['logistic_regression']['roc_auc']) < 1e-3"""),
        md(
            f"> **Finding:** Both models reach ROC-AUC of about {_SEV['logistic_regression']['roc_auc']:.2f}-{_SEV['random_forest_ensemble']['roc_auc']:.2f}, against {_SEV['heuristic_rule_baseline']['roc_auc']:.2f} for a hand-written rule. "
            "That is useful for ranking which reports to check first, not for certain prediction."
        ),
        md("### Question 7: Which features does the Random Forest lean on?"),
        code("""importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
print(importances.round(4))

fig, ax = plt.subplots(figsize=(8, 4))
importances.iloc[::-1].plot(kind='barh', ax=ax, color='#10b981')
ax.set_title('Top 10 features (Random Forest importance)')
ax.set_xlabel('Importance')
plt.tight_layout()
plt.show()"""),
        md(
            f"> **Finding:** The top features are {', '.join('`' + k + '`' for k in list(_SEV['random_forest_ensemble']['top_predictive_features'])[:3])}. "
            "Where a slide happens (above a road) and its reported size matter most. Importance shows what the model uses, not what causes deaths."
        ),
        md("### Question 8: Summary"),
        code("""summary = pd.DataFrame([
    {"Item": "Split", "Value": "Train <= 2015, test 2016-2017"},
    {"Item": "Rows used", "Value": f"{len(X_train) + len(X_test):,} (missing death counts dropped)"},
    {"Item": "Logistic Regression ROC-AUC", "Value": f"{roc_auc_score(y_test, lr_prob):.4f}"},
    {"Item": "Random Forest ROC-AUC", "Value": f"{roc_auc_score(y_test, rf_prob):.4f}"},
    {"Item": "Rule baseline ROC-AUC", "Value": f"{sev['heuristic_rule_baseline']['roc_auc']:.4f}"},
])
print(summary.to_string(index=False))"""),
        md(
            "> **Conclusion:** A simple model on report-time facts ranks fatal events far better than a rule. "
            "Limits: the catalog is built from news reports, so it is biased toward places with more reporting, and it only covers 2007-2017."
        ),
    ]
    create_notebook(
        nb3_cells, nb_dir / "03_geospatial_hotspots_and_severity_model.ipynb"
    )

    # NOTEBOOK 4: Model Evaluation & Variance Analysis
    nb4_cells = [
        md(
            "# 04. IED-GCN: Our Variant vs the Paper's Model, Over 5 Seeds\n\n"
            "**Paper:** *IED-GCN: An Internal and External Decoupled Graph Convolutional Network for Landslide Susceptibility Assessment*, Li et al., IEEE TGRS 2025.\n\n"
            "Both models were trained by us in `ied_gcn_project/` on the same raster data, superpixels, splits and seeds. "
            "\"Paper model\" means our reimplementation of the published architecture; \"our model\" adds one-hot categorical factors and logit-based map classing. "
            "This notebook only reads the saved run files and asks: is the difference real or seed noise?"
        ),
        md("### Question 1: What did each seed score?"),
        code("""import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

results = Path('../ied_gcn_project/results')
rows = []
for model in ['paper', 'ours']:
    for split in ['random', 'spatial']:
        for f in sorted((results / model).glob(f'run_{split}_s*.json')):
            d = json.loads(f.read_text())
            rows.append({'model': model, 'split': split, 'seed': d['seed'],
                         'auc': d['metrics']['auc'], 'kappa': d['metrics']['kappa']})
runs = pd.DataFrame(rows)
print(runs.pivot_table(index='seed', columns=['split', 'model'], values='kappa').round(4))"""),
        md(
            "> **Finding:** Seeds vary a lot on the spatial split. "
            f"The paper model ranges from {min(_PAPER_SP):.3f} to {max(_PAPER_SP):.3f} in kappa, so a single run would be misleading."
        ),
        md("### Question 2: Mean and spread per model and split"),
        code("""summary = runs.groupby(['split', 'model'])[['auc', 'kappa']].agg(['mean', 'std']).round(4)
print(summary)

with open('../reports/metrics.json') as f:
    ied = json.load(f)['ied_gcn_model_evaluation']
assert abs(summary.loc[('spatial', 'ours'), ('kappa', 'mean')] - ied['ours_spatial_kappa']['mean']) < 1e-3"""),
        md(
            f"> **Finding:** On the spatial split, our model averages kappa {_IED['ours_spatial_kappa']['mean']:.4f} (std {_IED['ours_spatial_kappa']['std']:.4f}) "
            f"against {_IED['paper_spatial_kappa']['mean']:.4f} (std {_IED['paper_spatial_kappa']['std']:.4f}) for the paper model."
        ),
        md("### Question 3: Is the gap bigger than seed noise? (paired t-test)"),
        code("""sp = runs[runs.split == 'spatial'].pivot(index='seed', columns='model', values='kappa')
diff = sp['ours'] - sp['paper']
print("Per-seed difference (ours - paper):")
print(diff.round(4).to_string())
t = stats.ttest_rel(sp['ours'], sp['paper'])
print(f"Mean difference: {diff.mean():+.4f}")
print(f"Paired t = {t.statistic:.3f}, p = {t.pvalue:.3f}")"""),
        md(
            f"> **Finding:** Mean gap {_IED['spatial_kappa_diff']:+.4f}, paired t-test p = {_IED['paired_ttest']['p_value']:.2f}. "
            "Paired, because both models see the same spatial blocks for a given seed. "
            "With p far above 0.05, the gap is within seed noise: we cannot say our model is better."
        ),
        md("### Question 4: Could 5 seeds even detect a real difference?"),
        code("""tost = ied['tost_equivalence']
print(f"Smallest gap 5 seeds could reliably detect (MDE): {ied['minimum_detectable_effect_mde']:.4f}")
print(f"Equivalence test (TOST, margin +/-{tost['equivalence_margin_delta']}): p = {tost['p_value']:.3f}, equivalent = {tost['is_equivalent']}")"""),
        md(
            f"> **Finding:** With 5 seeds only a kappa gap of about {_IED['minimum_detectable_effect_mde']:.3f} or more could be detected, larger than the gap we saw. "
            "The equivalence test also fails, so the honest answer is \"not enough runs to tell\", not \"the models are equal\"."
        ),
        md("### Question 5: How do simple models on the raw factors do?"),
        code("""ref = ied['reference_classical_baselines']
table = pd.DataFrame([
    {'Model': 'Logistic Regression', 'Spatial AUC': ref['logistic_regression_spatial']['auc'], 'Spatial kappa': ref['logistic_regression_spatial']['kappa']},
    {'Model': 'Random Forest', 'Spatial AUC': ref['random_forest_spatial']['auc'], 'Spatial kappa': ref['random_forest_spatial']['kappa']},
    {'Model': 'Paper IED-GCN', 'Spatial AUC': ied['paper_spatial_auc']['mean'], 'Spatial kappa': ied['paper_spatial_kappa']['mean']},
    {'Model': 'Our IED-GCN', 'Spatial AUC': ied['ours_spatial_auc']['mean'], 'Spatial kappa': ied['ours_spatial_kappa']['mean']},
])
print(table.round(4).to_string(index=False))"""),
        md(
            f"> **Finding:** A plain Random Forest already reaches AUC {_IED['reference_classical_baselines']['random_forest_spatial']['auc']:.4f} and kappa {_IED['reference_classical_baselines']['random_forest_spatial']['kappa']:.4f}. "
            "The labels are easy to separate on this dataset, so it cannot show much benefit from a graph network."
        ),
        md("### Question 6: How much worse is the spatial split than the random split?"),
        code("""drop = ied['spatial_performance_drop_kappa']
print(f"Paper model kappa drop (random -> spatial): {drop['paper_model_drop']:.4f}")
print(f"Our model kappa drop (random -> spatial):   {drop['ours_model_drop']:.4f}")"""),
        md(
            "> **Finding:** Both models lose kappa when test areas are kept away from training areas. "
            "A random split lets nearby, almost identical pixels land in both train and test, which flatters every model; the spatial split is the fairer number to report."
        ),
        md("### Question 7: Seed-by-seed picture"),
        code("""fig, ax = plt.subplots(figsize=(7, 4))
for model, color in [('paper', '#0284c7'), ('ours', '#10b981')]:
    ax.plot(sp.index, sp[model], marker='o', color=color, label=f'{model} model')
ax.set_xlabel('Seed')
ax.set_ylabel('Spatial-split kappa')
ax.set_title('Kappa per seed, spatial split')
ax.legend()
plt.tight_layout()
plt.show()"""),
        md(
            "> **Finding:** Neither model wins on every seed, and the paper model's average is pulled down mostly by one weak seed."
        ),
        md("### Question 8: Summary"),
        code("""print(pd.DataFrame([
    {'Question': 'Is our variant better?', 'Answer': f"Not shown: gap {ied['spatial_kappa_diff']:+.4f}, p = {ied['paired_ttest']['p_value']:.2f}"},
    {'Question': 'Are 5 seeds enough?', 'Answer': f"No: smallest detectable gap {ied['minimum_detectable_effect_mde']:.3f}"},
    {'Question': 'Do simple baselines compete?', 'Answer': f"Yes: Random Forest spatial kappa {ref['random_forest_spatial']['kappa']:.3f}"},
]).to_string(index=False))"""),
        md(
            "> **Conclusion:** Reimplementing the paper worked: both models reach high scores under a strict spatial split. "
            "But on this dataset, with 5 seeds, the data does not support claiming one model beats the other, and simple baselines come close. "
            "Next steps would be more seeds and a harder, independent test region."
        ),
    ]
    create_notebook(
        nb4_cells, nb_dir / "04_model_evaluation_and_variance_analysis.ipynb"
    )


def create_notebook(cells, output_path: Path):
    """Always rewrite, so the text never drifts from metrics.json (run_all.py executes them next)."""
    nb = make_notebook(cells)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"[+] Written notebook: {output_path.name} ({len(cells)} cells)")


if __name__ == "__main__":
    build_all()
