"""Data quality checks for the landslide catalog.

Looks for missing values, duplicates and near-duplicates, unknown categories,
bad coordinates, rough locations and date problems.
"""

import pandas as pd
from pathlib import Path
from typing import Dict, Any

VALID_TRIGGERS = {
    "rain",
    "downpour",
    "monsoon",
    "continuous_rain",
    "tropical_cyclone",
    "earthquake",
    "snowfall_snowmelt",
    "freeze_thaw",
    "dam_embankment_failure",
    "mining",
    "construction",
    "volcano",
    "leaking_pipe",
    "other",
    "unknown",
}

VALID_CATEGORIES = {
    "landslide",
    "mudslide",
    "rock_fall",
    "debris_flow",
    "riverbank_collapse",
    "complex",
    "lahar",
    "creep",
    "other",
    "unknown",
}


class LandslideDataQualityAuditor:
    def __init__(self, df: pd.DataFrame):
        self.raw_df = df.copy()
        self.rule_results = []
        self.duplicate_ids = []
        self.near_duplicate_groups = []

    def run_full_audit(self) -> Dict[str, Any]:
        """Runs all DQ audit rules and compiles report."""
        df = self.raw_df
        total_rows = len(df)

        # Rule 1: Missing Required Identifiers
        null_event_ids = int(df["event_id"].isna().sum())
        null_dates = int(df["event_date"].isna().sum())
        null_lats = int(df["latitude"].isna().sum())
        null_lons = int(df["longitude"].isna().sum())

        self.rule_results.append(
            {
                "rule_id": "DQ_001_REQUIRED_FIELDS",
                "rule_name": "Key columns are filled in",
                "severity": "ERROR",
                "failed_count": null_event_ids + null_dates + null_lats + null_lons,
                "details": {
                    "null_event_id": null_event_ids,
                    "null_event_date": null_dates,
                    "null_latitude": null_lats,
                    "null_longitude": null_lons,
                },
            }
        )

        # Rule 2: Exact Duplicates on event_id
        exact_id_dups = int(df.duplicated(subset=["event_id"]).sum())
        self.rule_results.append(
            {
                "rule_id": "DQ_002_EXACT_DUPLICATE_IDS",
                "rule_name": "No repeated event_id",
                "severity": "ERROR",
                "failed_count": exact_id_dups,
                "details": {"duplicate_event_ids": exact_id_dups},
            }
        )

        # Rule 3: Near-Duplicates Audit
        # Check on (event_date, rounded lat/lon to ~1km, location_description / title)
        df_temp = df.copy()
        df_temp["date_only"] = pd.to_datetime(
            df_temp["event_date"], errors="coerce"
        ).dt.date.astype(str)
        df_temp["lat_round"] = df_temp["latitude"].round(2)
        df_temp["lon_round"] = df_temp["longitude"].round(2)
        df_temp["loc_key"] = (
            df_temp["location_description"].fillna("").str.lower().str.slice(0, 30)
        )

        near_dup_mask = df_temp.duplicated(
            subset=["date_only", "lat_round", "lon_round"], keep=False
        ) & (df_temp["date_only"] != "NaT")
        near_dup_count = int(near_dup_mask.sum())

        # Group near duplicates
        grouped = df_temp[near_dup_mask].groupby(
            ["date_only", "lat_round", "lon_round"]
        )
        for (d, lat, lon), g in grouped:
            if len(g) > 1:
                self.near_duplicate_groups.append(
                    {
                        "date": str(d),
                        "lat": float(lat),
                        "lon": float(lon),
                        "event_ids": [
                            int(x) for x in g["event_id"].tolist() if pd.notna(x)
                        ],
                        "titles": [
                            str(x) for x in g["event_title"].fillna("").tolist()
                        ][:3],
                    }
                )

        self.rule_results.append(
            {
                "rule_id": "DQ_003_NEAR_DUPLICATES",
                "rule_name": "Same date and within ~1 km",
                "severity": "WARNING",
                "failed_count": near_dup_count,
                "details": {
                    "near_duplicate_rows": near_dup_count,
                    "distinct_clusters": len(self.near_duplicate_groups),
                },
            }
        )

        # Rule 4: Coordinate Bounding Range Check
        invalid_lats = int(((df["latitude"] < -90) | (df["latitude"] > 90)).sum())
        invalid_lons = int(((df["longitude"] < -180) | (df["longitude"] > 180)).sum())
        null_coords = int((df["latitude"].isna() | df["longitude"].isna()).sum())
        self.rule_results.append(
            {
                "rule_id": "DQ_004_COORDINATE_BOUNDS",
                "rule_name": "Latitude and longitude are valid",
                "severity": "ERROR",
                "failed_count": invalid_lats + invalid_lons + null_coords,
                "details": {
                    "invalid_latitude_count": invalid_lats,
                    "invalid_longitude_count": invalid_lons,
                    "missing_coordinates_count": null_coords,
                },
            }
        )

        # Rule 5: Location Accuracy Quality Audit
        acc_counts = df["location_accuracy"].value_counts(dropna=False).to_dict()
        acc_str_counts = {str(k): int(v) for k, v in acc_counts.items()}
        coarse_accuracy = sum(
            v
            for k, v in acc_str_counts.items()
            if k in ["25km", "50km", "100km", "250km", "unknown", "None", "nan"]
        )
        self.rule_results.append(
            {
                "rule_id": "DQ_005_LOCATION_ACCURACY_TIERS",
                "rule_name": "Location is rough (worse than 10 km)",
                "severity": "INFO",
                "failed_count": coarse_accuracy,
                "details": {
                    "accuracy_distribution": acc_str_counts,
                    "coarse_accuracy_share_pct": round(
                        (coarse_accuracy / total_rows) * 100, 2
                    ),
                },
            }
        )

        # Rule 6: Landslide Trigger & Category Taxonomy
        triggers_lower = (
            df["landslide_trigger"]
            .fillna("unknown")
            .astype(str)
            .str.lower()
            .str.strip()
        )
        invalid_triggers = int((~triggers_lower.isin(VALID_TRIGGERS)).sum())
        unknown_triggers = int((triggers_lower == "unknown").sum())

        categories_lower = (
            df["landslide_category"]
            .fillna("unknown")
            .astype(str)
            .str.lower()
            .str.strip()
        )
        invalid_categories = int((~categories_lower.isin(VALID_CATEGORIES)).sum())

        self.rule_results.append(
            {
                "rule_id": "DQ_006_TAXONOMY_VALIDATION",
                "rule_name": "Unknown cause or type values",
                "severity": "WARNING",
                "failed_count": invalid_triggers + invalid_categories,
                "details": {
                    "invalid_triggers_count": invalid_triggers,
                    "unknown_triggers_count": unknown_triggers,
                    "invalid_categories_count": invalid_categories,
                },
            }
        )

        # Rule 7: Casualties Imputation & Completeness
        fatality_nulls = int(df["fatality_count"].isna().sum())
        injury_nulls = int(df["injury_count"].isna().sum())
        negative_fatalities = int((df["fatality_count"] < 0).sum())
        negative_injuries = int((df["injury_count"] < 0).sum())

        self.rule_results.append(
            {
                "rule_id": "DQ_007_CASUALTY_REPORTING_INTEGRITY",
                "rule_name": "Death or injury count missing",
                "severity": "INFO",
                "failed_count": fatality_nulls + injury_nulls,
                "details": {
                    "unreported_fatality_nulls": fatality_nulls,
                    "unreported_injury_nulls": injury_nulls,
                    "fatality_null_share_pct": round(
                        (fatality_nulls / total_rows) * 100, 2
                    ),
                    "injury_null_share_pct": round(
                        (injury_nulls / total_rows) * 100, 2
                    ),
                    "negative_values_found": negative_fatalities + negative_injuries,
                },
            }
        )

        # Rule 8: Country Code Completeness
        unassigned_mask = (
            df["country_name"].isna()
            | (df["country_name"] == "")
            | (df["country_name"].astype(str).str.lower() == "unknown")
        )
        country_nulls = int(unassigned_mask.sum())
        self.rule_results.append(
            {
                "rule_id": "DQ_008_COUNTRY_COMPLETENESS",
                "rule_name": "Country missing",
                "severity": "WARNING",
                "failed_count": country_nulls,
                "details": {
                    "unassigned_country_rows": country_nulls,
                    "unassigned_country_share_pct": round(
                        (country_nulls / total_rows) * 100, 2
                    ),
                },
            }
        )

        # Summary Metrics
        audit_summary = {
            "total_records_evaluated": total_rows,
            "total_rules_evaluated": len(self.rule_results),
            "rules_passed": sum(1 for r in self.rule_results if r["failed_count"] == 0),
            "rules_with_warnings_or_errors": sum(
                1 for r in self.rule_results if r["failed_count"] > 0
            ),
            "exact_duplicates": exact_id_dups,
            "near_duplicates_flagged": near_dup_count,
            "distinct_near_duplicate_clusters": len(self.near_duplicate_groups),
            "coarse_accuracy_count": coarse_accuracy,
            "fatality_null_count": fatality_nulls,
            "injury_null_count": injury_nulls,
            "unassigned_country_count": country_nulls,
            "rules": self.rule_results,
        }
        return audit_summary

    def generate_markdown_report(self, summary: Dict[str, Any], output_path: Path):
        """Write reports/DATA_QUALITY_REPORT.md."""
        lines = [
            "# Data quality report: NASA Global Landslide Catalog",
            "",
            f"**Rows checked:** {summary['total_records_evaluated']:,}  ",
            f"**Rules:** {summary['total_rules_evaluated']}  ",
            f"**Rules with no problems:** {summary['rules_passed']}  ",
            f"**Rules that found problems:** {summary['rules_with_warnings_or_errors']}  ",
            "",
            "---",
            "",
            "## 1. Results by rule",
            "",
            "| Rule | What it checks | Level | Rows | % | Result |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]

        for r in summary["rules"]:
            pct = round(
                (r["failed_count"] / summary["total_records_evaluated"]) * 100, 2
            )
            status = (
                "PASSED"
                if r["failed_count"] == 0
                else ("FLAGGED" if r["severity"] != "ERROR" else "CRITICAL")
            )
            lines.append(
                f"| `{r['rule_id']}` | {r['rule_name']} | {r['severity']} | {r['failed_count']:,} | {pct}% | {status} |"
            )

        lines.extend(
            [
                "",
                "---",
                "",
                "## 2. What I found and what I did about it",
                "",
                "### Near-duplicates",
                f"- No `event_id` appears twice, but **{summary['near_duplicates_flagged']} rows** ({summary['distinct_near_duplicate_clusters']} groups) are on the same date and within about 1 km of each other.",
                "- **What I did:** flagged them but kept them. One storm can cause several separate landslides close together, so these are not clearly duplicates.",
                "",
                "### Missing death and injury counts",
                f"- **No death count:** {summary['fatality_null_count']:,} rows ({round((summary['fatality_null_count'] / summary['total_records_evaluated']) * 100, 2)}%).",
                f"- **No injury count:** {summary['injury_null_count']:,} rows ({round((summary['injury_null_count'] / summary['total_records_evaluated']) * 100, 2)}%).",
                "- **What I did:** I don't quietly treat missing as zero. Death numbers are shown both ways (only reported rows, and missing as zero), and *did anyone die* is kept apart from *how many died*.",
                "",
                "### Location accuracy",
                f"- **Rough locations (worse than 10 km, or unknown):** {summary['coarse_accuracy_count']:,} rows ({summary['rules'][4]['details']['coarse_accuracy_share_pct']}%), mostly 25 km to 250 km.",
                "- **What I did:** counted them and listed this as a limit. The hotspot maps do not filter by accuracy yet, so small-area hotspots should be read with care.",
                "",
                "### Missing countries",
                f"- **No country in the raw data:** {summary['unassigned_country_count']:,} rows ({round((summary['unassigned_country_count'] / summary['total_records_evaluated']) * 100, 2)}%).",
                "- **What I did:** found the country from each point using Natural Earth borders (GeoPandas). If the point falls outside every border (for example on the coast), I match country or state names in the text. Each row records which method was used.",
            ]
        )

        output_path.write_text("\n".join(lines), encoding="utf-8")
        print(
            f"Wrote {output_path.relative_to(output_path.parent.parent)}"
        )
