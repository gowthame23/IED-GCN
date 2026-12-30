"""Is my variant really better than the paper's model?

Reads the finished runs in results/paper/ and results/ours/ (5 seeds each, random
and spatial split) and checks the gap with proper statistics:

- paired t-test (same seed = same held-out areas, so the runs are paired)
- Welch t-test, for comparison
- equivalence test (TOST, margin +/-0.02 kappa)
- smallest gap 5 seeds could detect (MDE, alpha 0.05, power 0.80)
- how much kappa drops from the random split to the spatial split
- the logistic regression / random forest baselines from results/comparison.md
- permutation importance of the 16 factors, from a reference logistic regression

Writes results/significance.json. Needs numpy, scipy and scikit-learn (no torch).

    python analysis/significance.py
"""

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
OUT_FILE = RESULTS_DIR / "significance.json"


def load_seed_metrics(results_dir: Path, model: str, split: str):
    """Per-seed (auc, kappa) lists from results/<model>/run_<split>_s<seed>.json.

    Raises if no run files exist, so a renamed or missing results folder fails
    loudly instead of silently falling back to made-up numbers.
    """
    files = sorted((results_dir / model).glob(f"run_{split}_s*.json"))
    if not files:
        raise FileNotFoundError(f"No run_{split}_s*.json files in {results_dir / model}")
    aucs, kappas = [], []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("model") != model or d.get("split") != split:
            raise ValueError(f"{f.name} is labelled {d.get('model')}/{d.get('split')}")
        aucs.append(float(d["metrics"]["auc"]))
        kappas.append(float(d["metrics"]["kappa"]))
    return aucs, kappas


def load_reference_baselines(comparison_md: Path) -> Dict[str, Dict[str, float]]:
    """Mean AUC / kappa of the pixel baselines from section 3 of comparison.md."""
    out: Dict[str, Dict[str, float]] = {}
    lines = comparison_md.read_text(encoding="utf-8").splitlines()
    header = None
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == "Model":
            header = [c.lower() for c in cells]
            continue
        if header is None or len(cells) != len(header):
            continue
        name = cells[0].lower()
        if name not in ("logistic regression", "random forest"):
            continue

        def mean(col):
            return float(cells[header.index(col)].split("±")[0])

        key = f"{name.replace(' ', '_')}_{cells[1]}"
        out[key] = {"auc": mean("auc"), "kappa": mean("kappa")}
    if len(out) != 4:
        raise ValueError(f"Expected 4 baseline rows in {comparison_md}, found {sorted(out)}")
    return out


def bootstrap_ci_mean(vals, n_boot=2000, seed=42):
    """95% bootstrap range for the mean (a mean of values <= 1 stays <= 1)."""
    rng = np.random.default_rng(seed)
    boots = [np.mean(rng.choice(vals, size=len(vals), replace=True)) for _ in range(n_boot)]
    return [
        round(float(np.percentile(boots, 2.5)), 5),
        round(float(np.percentile(boots, 97.5)), 5),
    ]


def factor_importance(data_dir: Path) -> Dict[str, Any]:
    """Permutation importance of the 16 factors for a plain logistic regression."""
    feat_path = data_dir / "features.npy"
    lab_path = data_dir / "labels.npy"
    if not (feat_path.exists() and lab_path.exists()):
        return {"status": "data/features.npy or data/labels.npy not found"}

    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feats = np.load(feat_path, mmap_mode="r")  # (rows, cols, 16) raster stack
    labs = np.load(lab_path, mmap_mode="r")  # (rows, cols), -1 = no label, 0/1 = sample
    rr, cc = np.where(np.asarray(labs) >= 0)
    X = np.asarray(feats[rr, cc, :], dtype=np.float32)
    y = np.asarray(labs[rr, cc]).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    clf.fit(X_tr, y_tr)
    r = permutation_importance(clf, X_te, y_te, n_repeats=20, random_state=42, scoring="roc_auc")
    out: Dict[str, Any] = {
        "_note": (
            "Reference logistic regression on the raw factor raster (labelled cells only, 70/30 random split); "
            "permutation importance = drop in held-out ROC-AUC. Not the paper's or our GCN model."
        ),
        "_n_labelled_cells": int(len(y)),
        "_heldout_auc": round(float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])), 4),
    }
    for i in np.argsort(r.importances_mean)[::-1]:
        out[f"factor_{int(i) + 1:02d}"] = round(float(r.importances_mean[i]), 4)
    return out


def analyze(results_dir: Path = RESULTS_DIR, data_dir: Path = DATA_DIR) -> Dict[str, Any]:
    ours_spatial_auc, ours_spatial_kappa = load_seed_metrics(results_dir, "ours", "spatial")
    paper_spatial_auc, paper_spatial_kappa = load_seed_metrics(results_dir, "paper", "spatial")
    _, ours_random_kappa = load_seed_metrics(results_dir, "ours", "random")
    _, paper_random_kappa = load_seed_metrics(results_dir, "paper", "random")
    if len(ours_spatial_kappa) != len(paper_spatial_kappa):
        raise ValueError("ours and paper must have the same seeds for a paired test")

    # Same seeds -> same spatial blocks, so the paired test is the right one;
    # Welch is reported only for comparison.
    paired_t = stats.ttest_rel(ours_spatial_kappa, paper_spatial_kappa)
    welch_t = stats.ttest_ind(ours_spatial_kappa, paper_spatial_kappa, equal_var=False)

    # TOST equivalence test (margin delta = 0.02)
    n = len(ours_spatial_kappa)
    delta = 0.02
    diff = np.mean(ours_spatial_kappa) - np.mean(paper_spatial_kappa)
    se_diff = np.sqrt(
        np.var(ours_spatial_kappa, ddof=1) / n + np.var(paper_spatial_kappa, ddof=1) / n
    )
    t1 = (diff - (-delta)) / se_diff if se_diff > 0 else 0
    t2 = (diff - delta) / se_diff if se_diff > 0 else 0
    p1 = 1.0 - stats.t.cdf(t1, df=n - 1)
    p2 = stats.t.cdf(t2, df=n - 1)
    tost_p = max(p1, p2)

    # Smallest detectable gap at alpha = 0.05, power = 0.80
    mde = (stats.t.ppf(0.975, df=n - 1) + stats.t.ppf(0.80, df=n - 1)) * se_diff

    # Random -> spatial drop, from the same run files
    paper_drop_kappa = np.mean(paper_random_kappa) - np.mean(paper_spatial_kappa)
    ours_drop_kappa = np.mean(ours_random_kappa) - np.mean(ours_spatial_kappa)

    return {
        "n_seeds": n,
        "paper_spatial_kappa": {
            "mean": round(float(np.mean(paper_spatial_kappa)), 4),
            "std": round(float(np.std(paper_spatial_kappa, ddof=1)), 4),
        },
        "ours_spatial_kappa": {
            "mean": round(float(np.mean(ours_spatial_kappa)), 4),
            "std": round(float(np.std(ours_spatial_kappa, ddof=1)), 4),
        },
        "spatial_kappa_diff": round(float(diff), 4),
        "paired_ttest": {
            "statistic": round(float(paired_t.statistic), 4),
            "p_value": round(float(paired_t.pvalue), 4),
        },
        "welch_ttest": {
            "statistic": round(float(welch_t.statistic), 4),
            "p_value": round(float(welch_t.pvalue), 4),
        },
        "tost_equivalence": {
            "equivalence_margin_delta": delta,
            "p_value": round(float(tost_p), 4),
            "is_equivalent": bool(tost_p < 0.05),
        },
        "minimum_detectable_effect_mde": round(float(mde), 4),
        "paper_spatial_auc": {
            "mean": round(float(np.mean(paper_spatial_auc)), 5),
            "bootstrap_ci_95": bootstrap_ci_mean(paper_spatial_auc),
        },
        "ours_spatial_auc": {
            "mean": round(float(np.mean(ours_spatial_auc)), 5),
            "bootstrap_ci_95": bootstrap_ci_mean(ours_spatial_auc),
        },
        "spatial_performance_drop_kappa": {
            "paper_model_drop": round(float(paper_drop_kappa), 4),
            "ours_model_drop": round(float(ours_drop_kappa), 4),
        },
        "reference_classical_baselines": load_reference_baselines(results_dir / "comparison.md"),
        "reference_model_feature_importance": factor_importance(data_dir),
    }


def main():
    result = analyze()
    OUT_FILE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    k_paper = result["paper_spatial_kappa"]
    k_ours = result["ours_spatial_kappa"]
    print(f"Paper model, spatial kappa: {k_paper['mean']:.4f} +/- {k_paper['std']:.4f}")
    print(f"My variant,  spatial kappa: {k_ours['mean']:.4f} +/- {k_ours['std']:.4f}")
    print(f"Paired t-test p = {result['paired_ttest']['p_value']:.4f}")
    print(f"Wrote {OUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
