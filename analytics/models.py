"""Model results for the landslide project.

1. IED-GCN check: compares the paper version and my variant over 5 runs
   (paired t-test, Welch t-test, equivalence test, smallest detectable gap),
   adds logistic regression and random forest baselines, and measures how
   much scores drop when whole areas are held out.
2. Death prediction: will an event kill anyone? Trained on data up to 2015,
   tested on 2016-2017, using only what is known before the event.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    f1_score,
)
from sklearn.inspection import permutation_importance
from typing import Dict, Any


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
        mean = lambda col: float(cells[header.index(col)].split("±")[0])  # noqa: E731
        key = f"{name.replace(' ', '_')}_{cells[1]}"
        out[key] = {"auc": mean("auc"), "kappa": mean("kappa")}
    if len(out) != 4:
        raise ValueError(f"Expected 4 baseline rows in {comparison_md}, found {sorted(out)}")
    return out


def analyze_ied_gcn_model_results(base_path: Path) -> Dict[str, Any]:
    """
    Parses and statistically evaluates IED-GCN model results from ied_gcn_project/results/.
    """
    results_dir = base_path / "ied_gcn_project" / "results"
    ours_spatial_auc, ours_spatial_kappa = load_seed_metrics(results_dir, "ours", "spatial")
    paper_spatial_auc, paper_spatial_kappa = load_seed_metrics(results_dir, "paper", "spatial")
    _, ours_random_kappa = load_seed_metrics(results_dir, "ours", "random")
    _, paper_random_kappa = load_seed_metrics(results_dir, "paper", "random")
    if len(ours_spatial_kappa) != len(paper_spatial_kappa):
        raise ValueError("ours and paper must have the same seeds for a paired test")

    # Bootstrap CIs for the mean AUC (a mean of values <= 1 stays <= 1)
    def bootstrap_ci_auc(vals, n_boot=2000, seed=42):
        rng = np.random.default_rng(seed)
        boots = [
            np.mean(rng.choice(vals, size=len(vals), replace=True))
            for _ in range(n_boot)
        ]
        return [
            round(float(np.percentile(boots, 2.5)), 5),
            round(float(np.percentile(boots, 97.5)), 5),
        ]

    ours_auc_ci = bootstrap_ci_auc(ours_spatial_auc)
    paper_auc_ci = bootstrap_ci_auc(paper_spatial_auc)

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

    # Minimum Detectable Effect at alpha=0.05, power=0.80
    mde = (stats.t.ppf(0.975, df=n - 1) + stats.t.ppf(0.80, df=n - 1)) * se_diff

    # Random -> spatial degradation, from the same run files
    paper_drop_kappa = np.mean(paper_random_kappa) - np.mean(paper_spatial_kappa)
    ours_drop_kappa = np.mean(ours_random_kappa) - np.mean(ours_spatial_kappa)

    # Pixel baselines computed by ied_gcn_project/compare.py
    ref_models = load_reference_baselines(results_dir / "comparison.md")

    # Reference Permutation Importance on features.npy if present
    feat_path = base_path / "ied_gcn_project" / "data" / "features.npy"
    lab_path = base_path / "ied_gcn_project" / "data" / "labels.npy"
    feature_importance_ref = {}

    if feat_path.exists() and lab_path.exists():
        try:
            from sklearn.model_selection import train_test_split
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.metrics import roc_auc_score

            feats = np.load(
                feat_path, mmap_mode="r"
            )  # (rows, cols, n_factors) raster stack
            labs = np.load(
                lab_path, mmap_mode="r"
            )  # (rows, cols), -1 = no label, 0/1 = sample
            rr, cc = np.where(np.asarray(labs) >= 0)
            X = np.asarray(feats[rr, cc, :], dtype=np.float32)
            y = np.asarray(labs[rr, cc]).astype(int)
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            clf = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
            )
            clf.fit(X_tr, y_tr)
            r = permutation_importance(
                clf, X_te, y_te, n_repeats=20, random_state=42, scoring="roc_auc"
            )
            feature_importance_ref["_note"] = (
                "Reference logistic regression on the raw factor raster (labelled cells only, 70/30 random split); "
                "permutation importance = drop in held-out ROC-AUC. Not the paper's or our GCN model."
            )
            feature_importance_ref["_n_labelled_cells"] = int(len(y))
            feature_importance_ref["_heldout_auc"] = round(
                float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])), 4
            )
            for i in np.argsort(r.importances_mean)[::-1]:
                feature_importance_ref[f"factor_{int(i) + 1:02d}"] = round(
                    float(r.importances_mean[i]), 4
                )
        except Exception as e:
            feature_importance_ref["status"] = f"Computation note: {e}"

    return {
        "n_seeds": len(ours_spatial_kappa),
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
            "bootstrap_ci_95": paper_auc_ci,
        },
        "ours_spatial_auc": {
            "mean": round(float(np.mean(ours_spatial_auc)), 5),
            "bootstrap_ci_95": ours_auc_ci,
        },
        "spatial_performance_drop_kappa": {
            "paper_model_drop": round(float(paper_drop_kappa), 4),
            "ours_model_drop": round(float(ours_drop_kappa), 4),
        },
        "reference_classical_baselines": ref_models,
        "reference_model_feature_importance": feature_importance_ref,
    }


def train_and_evaluate_severity_prediction_model(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Trains a predictive model for 'any fatality' P(fatalities > 0)
    using strictly pre-incident features with a time-based train/test split.
    Train: <= 2015, Test: 2016-2017.
    """
    df_clean = df.copy()
    df_clean["event_date"] = pd.to_datetime(df_clean["event_date"], errors="coerce")
    df_clean = df_clean.dropna(subset=["event_date", "latitude", "longitude"])

    # Target: 1 if fatality_count > 0 else 0. Events with no reported death
    # count are dropped: "not reported" is not the same as "nobody died".
    n_missing_target = int(df_clean["fatality_count"].isna().sum())
    df_clean = df_clean.dropna(subset=["fatality_count"])
    df_clean["target_fatal"] = (df_clean["fatality_count"] > 0).astype(int)

    # Feature space (Known at report time only)
    feature_cols = [
        "landslide_trigger",
        "landslide_category",
        "landslide_size",
        "landslide_setting",
        "location_accuracy",
        "is_southern_hemisphere",
        "event_month",
    ]

    for col in [
        "landslide_trigger",
        "landslide_category",
        "landslide_size",
        "landslide_setting",
        "location_accuracy",
    ]:
        df_clean[col] = (
            df_clean[col].fillna("unknown").astype(str).str.lower().str.strip()
        )

    df_clean["event_month"] = df_clean["event_date"].dt.month.fillna(6).astype(int)
    df_clean["is_southern_hemisphere"] = (df_clean["latitude"] < 0).astype(int)

    # One-hot encode categoricals
    X_raw = df_clean[feature_cols]
    X_encoded = pd.get_dummies(
        X_raw,
        columns=[
            "landslide_trigger",
            "landslide_category",
            "landslide_size",
            "landslide_setting",
            "location_accuracy",
        ],
        drop_first=True,
    )
    y = df_clean["target_fatal"].values

    # Time-based split
    train_mask = df_clean["event_date"].dt.year <= 2015
    test_mask = df_clean["event_date"].dt.year >= 2016

    X_train = X_encoded[train_mask]
    y_train = y[train_mask]
    X_test = X_encoded[test_mask]
    y_test = y[test_mask]

    # Baseline 1: Majority Class
    majority_pred = np.zeros(len(y_test))
    base_acc = np.mean(majority_pred == y_test)
    base_brier = brier_score_loss(y_test, majority_pred)

    # Baseline 2: Rule Baseline (Fatal if trigger == downpour or rain and size in [large, very_large])
    rule_pred = np.zeros(len(X_test))
    for i, (_, row) in enumerate(df_clean[test_mask].iterrows()):
        trig = row["landslide_trigger"]
        sz = row["landslide_size"]
        if trig in ["downpour", "tropical_cyclone", "monsoon"] or sz in [
            "large",
            "very_large",
            "catastrophic",
        ]:
            rule_pred[i] = 1.0

    rule_acc = np.mean((rule_pred > 0.5) == y_test)
    rule_auc = roc_auc_score(y_test, rule_pred) if len(np.unique(y_test)) > 1 else 0.5
    rule_f1 = f1_score(y_test, rule_pred > 0.5)

    # Model 1: Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_prob = lr.predict_proba(X_test)[:, 1]
    lr_auc = roc_auc_score(y_test, lr_prob)
    lr_f1 = f1_score(y_test, lr_prob > 0.3)
    lr_brier = brier_score_loss(y_test, lr_prob)

    # Model 2: Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    rf_prob = rf.predict_proba(X_test)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_prob)
    rf_f1 = f1_score(y_test, rf_prob > 0.3)
    rf_brier = brier_score_loss(y_test, rf_prob)

    # Feature Importance from Random Forest
    importances = rf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    top_features = {}
    for i in sorted_idx[:6]:
        top_features[X_encoded.columns[i]] = round(float(importances[i]), 4)

    return {
        "split_type": "Temporal (Train: <= 2015, Test: 2016-2017)",
        "rows_dropped_missing_fatality_count": n_missing_target,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_base_rate_fatal": round(float(np.mean(y_test)), 4),
        "majority_class_baseline": {
            "accuracy": round(float(base_acc), 4),
            "brier_score": round(float(base_brier), 4),
        },
        "heuristic_rule_baseline": {
            "roc_auc": round(float(rule_auc), 4),
            "f1_score": round(float(rule_f1), 4),
            "accuracy": round(float(rule_acc), 4),
        },
        "logistic_regression": {
            "roc_auc": round(float(lr_auc), 4),
            "f1_score": round(float(lr_f1), 4),
            "brier_score": round(float(lr_brier), 4),
        },
        "random_forest_ensemble": {
            "roc_auc": round(float(rf_auc), 4),
            "f1_score": round(float(rf_f1), 4),
            "brier_score": round(float(rf_brier), 4),
            "top_predictive_features": top_features,
        },
    }
