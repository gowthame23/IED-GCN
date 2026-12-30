"""Checks that the saved results, the statistics and the notebook agree.

These tests need no torch: they read the finished runs in results/ and
recompute the statistics from them.
"""

import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import significance  # noqa: E402

RESULTS = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]


def test_every_run_file_is_present_and_sane():
    for model in ["paper", "ours"]:
        for split in ["random", "spatial"]:
            for seed in SEEDS:
                f = RESULTS / model / f"run_{split}_s{seed}.json"
                assert f.exists(), f"missing {f.relative_to(ROOT)}"
                d = json.loads(f.read_text(encoding="utf-8"))
                assert d["model"] == model and d["split"] == split and d["seed"] == seed
                for key in ["auc", "kappa"]:
                    assert 0.0 <= d["metrics"][key] <= 1.0


def test_saved_statistics_match_a_fresh_run():
    saved = json.loads((RESULTS / "significance.json").read_text(encoding="utf-8"))
    assert significance.analyze() == saved


def test_headline_numbers():
    s = json.loads((RESULTS / "significance.json").read_text(encoding="utf-8"))
    assert s["n_seeds"] == 5
    assert s["ours_spatial_kappa"]["mean"] == 0.9777
    assert s["paper_spatial_kappa"]["mean"] == 0.9691
    # The gap is not significant: this is the honest result the README reports.
    assert s["paired_ttest"]["p_value"] > 0.05
    assert s["tost_equivalence"]["is_equivalent"] is False
    base = s["reference_classical_baselines"]
    assert base["logistic_regression_spatial"]["kappa"] == 0.9238
    assert base["random_forest_spatial"]["kappa"] == 0.9408


def test_notebook_ran_without_errors():
    nb = json.loads((ROOT / "notebooks" / "model_comparison.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 8
    for i, cell in enumerate(code_cells, start=1):
        outputs = cell.get("outputs", [])
        assert outputs, f"code cell {i} has no outputs"
        assert all(o.get("output_type") != "error" for o in outputs), f"code cell {i} raised an error"


def test_no_stray_large_or_cache_files():
    allowed_large = {"data/features.npy"}
    limit = 25 * 1024 * 1024
    problems = []
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d != ".git"]
        for d in dirs:
            if d in ("__pycache__", "node_modules", ".ipynb_checkpoints"):
                problems.append(f"{Path(root, d).relative_to(ROOT)}")
        for f in files:
            p = Path(root, f)
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            if p.stat().st_size > limit and rel not in allowed_large:
                problems.append(f"{rel} is {p.stat().st_size // (1024 * 1024)} MB")
    assert not problems, problems
