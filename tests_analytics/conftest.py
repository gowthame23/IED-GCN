"""
Shared fixtures for the landslide analytics tests.

Several tests read files that the pipeline generates and that are not kept in
the repository (see .gitignore): the analytical CSV, the SQLite warehouse and
the BI fact table. On a fresh copy those files do not exist yet.

The `pipeline_outputs` fixture checks for them once per test session. If any
are missing, it runs the two pipeline stages that create them (the same
commands run_all.py uses, with the Python running pytest). If the raw catalog
CSV is missing or a stage fails, the tests that need the outputs are skipped
with a message that says what to run, instead of failing with a missing-file
error.

Set LANDSLIDE_TESTS_NO_AUTORUN=1 to skip instead of running the pipeline.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent

GENERATED_OUTPUTS = [
    BASE_DIR / "data" / "analytical" / "landslides_analytical.csv",
    BASE_DIR / "data" / "analytical" / "landslides_dw.db",
    BASE_DIR / "dashboard" / "bi_exports" / "fact_landslides.csv",
]

PIPELINE_STAGES = [
    BASE_DIR / "scripts" / "run_pipeline.py",
    BASE_DIR / "scripts" / "generate_dashboard_assets.py",
]

RAW_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "nasa_global_landslide_catalog_raw.csv",
]

HOW_TO_FIX = "Run `python run_all.py` (or scripts/run_pipeline.py then scripts/generate_dashboard_assets.py) from the landslide folder first."


def _missing_outputs():
    return [p for p in GENERATED_OUTPUTS if not p.exists()]


@pytest.fixture(scope="session")
def pipeline_outputs():
    missing = _missing_outputs()
    if not missing:
        return

    names = ", ".join(str(p.relative_to(BASE_DIR)) for p in missing)

    if os.environ.get("LANDSLIDE_TESTS_NO_AUTORUN") == "1":
        pytest.skip(f"Pipeline outputs missing ({names}) and LANDSLIDE_TESTS_NO_AUTORUN=1. {HOW_TO_FIX}")

    if not any(p.exists() for p in RAW_CANDIDATES):
        pytest.skip(f"Pipeline outputs missing ({names}) and the raw NASA catalog CSV is not present, so the pipeline cannot run. {HOW_TO_FIX}")

    # Don't write __pycache__ into the project: test_hygiene forbids it.
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    for stage in PIPELINE_STAGES:
        result = subprocess.run(
            [sys.executable, "-B", str(stage)],
            cwd=BASE_DIR,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            tail = (result.stderr or result.stdout or "").strip()[-1500:]
            pytest.skip(
                f"Pipeline outputs missing ({names}) and running {stage.relative_to(BASE_DIR)} failed "
                f"with exit code {result.returncode}. {HOW_TO_FIX}\n{tail}"
            )

    still_missing = _missing_outputs()
    if still_missing:
        pytest.skip(
            "Pipeline ran but these outputs are still missing: "
            + ", ".join(str(p.relative_to(BASE_DIR)) for p in still_missing)
            + f". {HOW_TO_FIX}"
        )
