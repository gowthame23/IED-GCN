"""Checks that the saved results, the statistics and the notebook agree.

These tests need no torch: they read the finished runs in results/ and
recompute the statistics from them.
"""

import json
import os
import subprocess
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


def _files_git_would_commit():
    """Tracked files plus new files that .gitignore does not exclude, or None without git."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [line for line in out.splitlines() if line and (ROOT / line).is_file()]


def test_no_stray_large_or_cache_files():
    """Nothing that would be committed is a cache folder or a file over 25 MB.

    Caches that .gitignore excludes (for example tests/__pycache__, which Python writes
    while importing this file) are fine: git never commits them.
    """
    allowed_large = {"data/features.npy"}
    limit = 25 * 1024 * 1024
    cache_dirs = {"__pycache__", "node_modules", ".ipynb_checkpoints", ".pytest_cache"}
    files = _files_git_would_commit()
    if files is None:  # no git (e.g. a zip download): walk the folder, skipping ignored caches
        files = []
        for root, dirs, names in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d != ".git" and d not in cache_dirs and d != ".venv"]
            files += [str(Path(root, n).relative_to(ROOT)) for n in names]
    problems = []
    for rel in files:
        rel = rel.replace("\\", "/")
        if cache_dirs & set(rel.split("/")[:-1]):
            problems.append(f"{rel} is inside a cache folder")
        size = (ROOT / rel).stat().st_size
        if size > limit and rel not in allowed_large:
            problems.append(f"{rel} is {size / (1024 * 1024):.1f} MB (limit 25 MB)")
    assert not problems, problems
