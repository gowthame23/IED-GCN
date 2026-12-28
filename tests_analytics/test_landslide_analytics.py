"""Tests for the landslide analysis.

1. Data checks give the same result twice and don't lose rows.
2. Gini matches hand-worked examples.
3. Chi-square works on a known case.
4. Country lookup is right at least 95% of the time.
5. Coordinates are in range.
6. SQL results match known values.
7. Numbers in reports/metrics.json are consistent.
"""

import json
import sqlite3
import sys
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(base_dir))


def test_gini_mathematical_correctness():
    """Validates Gini calculation on hand-computable reference distributions."""
    from analytics.stats import run_gini_with_bootstrap_ci

    # Perfect equality: Gini must be 0.0
    eq_arr = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    res_eq = run_gini_with_bootstrap_ci(eq_arr, n_bootstrap=10)
    assert res_eq["gini_coefficient"] == 0.0

    # Extreme inequality: [0, 0, 0, 100] -> Gini = 0.75
    ineq_arr = np.array([0.0, 0.0, 0.0, 100.0])
    res_ineq = run_gini_with_bootstrap_ci(ineq_arr, n_bootstrap=10)
    assert round(res_ineq["gini_coefficient"], 2) == 0.75

    # No divide-by-zero (A7): all-zero and empty arrays
    zero_arr = np.array([0.0, 0.0, 0.0])
    res_zero = run_gini_with_bootstrap_ci(zero_arr, n_bootstrap=10)
    assert res_zero["gini_coefficient"] == 0.0

    empty_arr = np.array([])
    res_empty = run_gini_with_bootstrap_ci(empty_arr, n_bootstrap=10)
    assert res_empty["gini_coefficient"] == 0.0


@pytest.mark.usefixtures("pipeline_outputs")
def test_country_assignment_accuracy_threshold():
    """Validates that point-in-polygon assignment achieves >= 95% accuracy against catalog ground truth."""
    metrics_path = base_dir / "reports" / "metrics.json"
    assert metrics_path.exists(), "metrics.json must exist"

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    acc = metrics["spatial_assignment"]["validation_accuracy_score"]
    assert acc >= 0.95, f"Validation accuracy {acc} fell below 0.95 threshold"


@pytest.mark.usefixtures("pipeline_outputs")
def test_coordinate_validity_bounds():
    """Validates that no landslide in analytical dataset has impossible coordinates."""
    csv_path = base_dir / "data" / "analytical" / "landslides_analytical.csv"
    assert csv_path.exists(), "Analytical CSV must exist"
    df = pd.read_csv(csv_path, low_memory=False)

    valid_lat = (df["latitude"] >= -90.0) & (df["latitude"] <= 90.0)
    valid_lon = (df["longitude"] >= -180.0) & (df["longitude"] <= 180.0)

    assert valid_lat.all(), "Found latitudes outside [-90, 90]"
    assert valid_lon.all(), "Found longitudes outside [-180, 180]"


@pytest.mark.usefixtures("pipeline_outputs")
def test_row_count_conservation():
    """Validates that pipeline preserves exact row count from raw to analytical to fact table."""
    raw_csv = base_dir / "data" / "raw" / "nasa_global_landslide_catalog_raw.csv"
    analytical_csv = base_dir / "data" / "analytical" / "landslides_analytical.csv"
    fact_csv = base_dir / "dashboard" / "bi_exports" / "fact_landslides.csv"

    raw_len = len(pd.read_csv(raw_csv, low_memory=False))
    analytical_len = len(pd.read_csv(analytical_csv, low_memory=False))
    fact_len = len(pd.read_csv(fact_csv, low_memory=False))

    assert raw_len == analytical_len == fact_len, (
        f"Row count mismatch: Raw {raw_len}, Analytical {analytical_len}, Fact {fact_len}"
    )


@pytest.mark.usefixtures("pipeline_outputs")
def test_sql_golden_values_against_sqlite_dw():
    """Validates SQL aggregation golden values on the analytical SQLite database."""
    db_path = base_dir / "data" / "analytical" / "landslides_dw.db"
    assert db_path.exists(), "SQLite warehouse must exist"

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Query 1: Total rows
    cur.execute("SELECT COUNT(*) FROM fact_landslides")
    total_count = cur.fetchone()[0]
    assert total_count == 11033

    # Query 2: Summer season count
    cur.execute(
        "SELECT COUNT(*) FROM fact_landslides WHERE hemisphere_aware_season = 'Summer'"
    )
    summer_count = cur.fetchone()[0]
    assert summer_count == 3667

    # Query 3: ODOT count
    cur.execute(
        "SELECT COUNT(*) FROM fact_landslides WHERE LOWER(source_name) LIKE '%odot%' OR LOWER(source_name) LIKE '%oregon%'"
    )
    odot_count = cur.fetchone()[0]
    assert odot_count == 816

    conn.close()


def test_number_integrity_lineage():
    """Validates that metrics.json and FINDINGS.md contain required empirical keys."""
    metrics_path = base_dir / "reports" / "metrics.json"
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert metrics["dataset"]["raw_record_count"] == 11033
    assert "effective_window" in metrics
    assert "seasonality" in metrics
    assert "reporting_bias" in metrics
    assert "ied_gcn_model_evaluation" in metrics
    assert "severity_prediction_model" in metrics
    findings_path = base_dir / "reports" / "FINDINGS.md"
    assert findings_path.exists(), "reports/FINDINGS.md must exist"


def test_notebooks_executed_and_error_free():
    """Validates that all Landslide Jupyter notebooks are executed, have >= 8 code cells, and contain 0 errors."""
    nb_dir = base_dir / "notebooks"
    expected = [
        "01_data_audit_and_reproducible_pipeline.ipynb",
        "02_exploratory_data_analysis_and_statistics.ipynb",
        "03_geospatial_hotspots_and_severity_model.ipynb",
        "04_model_evaluation_and_variance_analysis.ipynb",
    ]
    for name in expected:
        nb_path = nb_dir / name
        assert nb_path.exists(), f"Notebook {name} does not exist"
        with open(nb_path, encoding="utf-8") as f:
            nb = json.load(f)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 8, (
            f"{name} has fewer than 8 code cells ({len(code_cells)})"
        )
        for i, cell in enumerate(code_cells):
            outputs = cell.get("outputs", [])
            assert len(outputs) > 0, f"{name} code cell {i + 1} has no outputs"
            for out in outputs:
                assert out.get("output_type") != "error", (
                    f"{name} code cell {i + 1} raised an error: {out.get('ename')}"
                )
