"""Statistics for the landslide data.

1. Rayleigh test: are landslides spread over the year or bunched in a season? (L3)
2. Pettitt test: when did the way events were reported change? (L2)
3. Missing death counts: results with them left out vs counted as zero. (L4)
4. Kruskal-Wallis with Dunn-Holm: do triggers differ in deaths? (L5)
5. Mann-Whitney U: rain vs other triggers, with effect size and bootstrap CIs. (L5)
6. Gini: how unevenly events are spread across countries, with bootstrap CIs. (L6)
7. Events per person, using World Bank 2015 population. (L6)
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any


def run_circular_rayleigh_test(dates_series: pd.Series) -> Dict[str, Any]:
    """
    Computes Rayleigh's test for circular uniformity on day-of-year angles.
    theta = 2 * pi * (day_of_year / 365.25)
    Returns mean direction, resultant vector length R_bar, Rayleigh's Z, and p-value.
    """
    valid_dates = pd.to_datetime(dates_series, errors="coerce").dropna()
    n = len(valid_dates)
    if n == 0:
        return {"n": 0, "r_bar": 0.0, "z_stat": 0.0, "p_value": 1.0}

    doy = valid_dates.dt.dayofyear.values
    theta = 2.0 * np.pi * (doy / 365.25)

    c = np.sum(np.cos(theta))
    s = np.sum(np.sin(theta))

    r_bar = np.sqrt(c**2 + s**2) / n
    mean_angle = np.arctan2(s, c)
    if mean_angle < 0:
        mean_angle += 2.0 * np.pi

    peak_day_of_year = (mean_angle / (2.0 * np.pi)) * 365.25

    # Rayleigh's Z statistic
    z = n * (r_bar**2)
    # P-value approximation with finite sample correction (Mardia & Jupp 2000)
    p_val = np.exp(-z) * (
        1.0
        + (2.0 * z - z**2) / (4.0 * n)
        - (24.0 * z - 132.0 * z**2 + 76.0 * z**3 - 9.0 * z**4) / (288.0 * n**2)
    )
    p_val = max(0.0, min(1.0, float(p_val)))

    return {
        "n": int(n),
        "r_bar": round(float(r_bar), 4),
        "z_statistic": round(float(z), 4),
        "p_value": float(p_val),
        "mean_angle_rad": round(float(mean_angle), 4),
        "peak_day_of_year": round(float(peak_day_of_year), 1),
    }


def run_pettitt_changepoint_test(monthly_counts: pd.Series) -> Dict[str, Any]:
    """
    Pettitt's non-parametric rank test for a single changepoint in time series.
    Tests H0: No changepoint vs H1: Changepoint at tau.
    """
    y = monthly_counts.values
    n = len(y)
    if n < 4:
        return {"changepoint_index": 0, "k_stat": 0, "p_value": 1.0}

    # Compute rank-based Mann-Whitney statistics for each potential split
    ranks = stats.rankdata(y)
    u_vals = np.zeros(n)
    for t in range(n):
        u_vals[t] = 2 * np.sum(ranks[: t + 1]) - (t + 1) * (n + 1)

    k_stat = np.max(np.abs(u_vals))
    tau = np.argmax(np.abs(u_vals))

    # P-value approximation
    p_val = 2.0 * np.exp(-6.0 * (k_stat**2) / (n**3 + n**2))
    p_val = max(0.0, min(1.0, float(p_val)))

    return {
        "total_months": int(n),
        "changepoint_index": int(tau),
        "k_statistic": float(k_stat),
        "p_value": float(p_val),
    }


def run_two_part_casualty_model(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Evaluates casualty reporting under Reported-Only vs Zero-Imputed regimes,
    and models fatality as a two-part process:
    Part 1: P(fatalities > 0)
    Part 2: Severity distribution among fatal events (mean, median, p90).
    """
    total_events = len(df)
    raw_fatal = df["fatality_count"]
    reported_fatal = raw_fatal.dropna()
    imputed_fatal = raw_fatal.fillna(0.0)

    # Part 1: Incidence
    fatal_reported_positive = (reported_fatal > 0).sum()
    p_any_reported = (
        fatal_reported_positive / len(reported_fatal) if len(reported_fatal) > 0 else 0
    )
    p_any_imputed = fatal_reported_positive / total_events

    # Part 2: Severity among positives
    positives = reported_fatal[reported_fatal > 0]

    return {
        "total_events": int(total_events),
        "reported_fatal_count": int(len(reported_fatal)),
        "unreported_null_count": int(raw_fatal.isna().sum()),
        "unreported_null_pct": round((raw_fatal.isna().sum() / total_events) * 100, 2),
        "regime_reported_only": {
            "mean_fatalities": round(float(reported_fatal.mean()), 2),
            "median_fatalities": round(float(reported_fatal.median()), 2),
            "p_any_fatality": round(float(p_any_reported), 4),
            "fatal_events_count": int(fatal_reported_positive),
        },
        "regime_zero_imputed": {
            "mean_fatalities": round(float(imputed_fatal.mean()), 2),
            "median_fatalities": round(float(imputed_fatal.median()), 2),
            "p_any_fatality": round(float(p_any_imputed), 4),
            "fatal_events_count": int(fatal_reported_positive),
        },
        "severity_given_fatal": {
            "mean_fatalities_given_fatal": round(float(positives.mean()), 2),
            "median_fatalities_given_fatal": round(float(positives.median()), 2),
            "p90_fatalities_given_fatal": round(float(positives.quantile(0.90)), 2),
            "p95_fatalities_given_fatal": round(float(positives.quantile(0.95)), 2),
            "max_fatalities": int(positives.max()) if len(positives) > 0 else 0,
        },
    }


def run_kruskal_wallis_with_dunn_holm(
    df: pd.DataFrame,
    group_col: str = "landslide_trigger",
    val_col: str = "fatality_count",
) -> Dict[str, Any]:
    """
    Computes Kruskal-Wallis H test, Epsilon-squared effect size,
    and Dunn's post-hoc pairwise rank sums with Holm-Bonferroni correction.
    Excludes groups with N < 10. Handles 'unknown' explicitly.
    """
    sub = df[[group_col, val_col]].copy()
    sub[val_col] = sub[val_col].fillna(0.0)
    sub[group_col] = (
        sub[group_col].fillna("unknown").astype(str).str.lower().str.strip()
    )

    groups = {}
    for name, grp in sub.groupby(group_col):
        if len(grp) >= 10:
            groups[name] = grp[val_col].values

    group_names = sorted(groups.keys())
    k = len(group_names)
    n = sum(len(v) for v in groups.values())

    if k < 2:
        return {"kruskal_h": 0.0, "p_value": 1.0, "epsilon_squared": 0.0}

    # Kruskal-Wallis H
    h_stat, p_val = stats.kruskal(*[groups[g] for g in group_names])

    # Epsilon-squared: (H - k + 1) / (n - k)
    eps_sq = (h_stat - k + 1.0) / (n - k) if n > k else 0.0
    eps_sq = max(0.0, min(1.0, float(eps_sq)))

    # Dunn's pairwise test
    all_vals = np.concatenate([groups[g] for g in group_names])
    all_ranks = stats.rankdata(all_vals)

    group_rank_means = {}
    group_ns = {}
    curr = 0
    for g in group_names:
        gn = len(groups[g])
        gr = all_ranks[curr : curr + gn]
        group_rank_means[g] = np.mean(gr)
        group_ns[g] = gn
        curr += gn

    # Tie correction factor
    _, tie_counts = np.unique(all_vals, return_counts=True)
    c_tie = (
        1.0 - np.sum(tie_counts**3 - tie_counts) / (n**3 - n) if (n**3 - n) > 0 else 1.0
    )
    sigma = np.sqrt((n * (n + 1) / 12.0) * c_tie)

    pairwise_comparisons = []
    p_raw = []
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            g1, g2 = group_names[i], group_names[j]
            diff = group_rank_means[g1] - group_rank_means[g2]
            se = sigma * np.sqrt(1.0 / group_ns[g1] + 1.0 / group_ns[g2])
            z = diff / se if se > 0 else 0.0
            p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
            pairs.append((g1, g2, z, p))
            p_raw.append(p)

    # Holm-Bonferroni correction
    m = len(p_raw)
    sorted_indices = np.argsort(p_raw)
    adj_p = np.zeros(m)
    for rank_idx, orig_idx in enumerate(sorted_indices):
        multiplier = m - rank_idx
        adj = p_raw[orig_idx] * multiplier
        adj_p[orig_idx] = min(1.0, adj)

    # Enforce monotonicity
    for i in range(1, m):
        prev_idx = sorted_indices[i - 1]
        curr_idx = sorted_indices[i]
        adj_p[curr_idx] = max(adj_p[curr_idx], adj_p[prev_idx])

    for idx, (g1, g2, z, p) in enumerate(pairs):
        pairwise_comparisons.append(
            {
                "group_1": g1,
                "group_2": g2,
                "z_stat": round(float(z), 3),
                "p_raw": float(p),
                "p_holm_adjusted": float(adj_p[idx]),
                "is_significant_05": bool(adj_p[idx] < 0.05),
            }
        )

    return {
        "total_observations": int(n),
        "groups_count": int(k),
        "group_names": group_names,
        "kruskal_h_statistic": round(float(h_stat), 4),
        "p_value": float(p_val),
        "epsilon_squared": round(float(eps_sq), 4),
        "effect_size_interpretation": "Large"
        if eps_sq >= 0.14
        else ("Medium" if eps_sq >= 0.06 else "Small"),
        "dunn_holm_pairwise_sample": [
            p for p in pairwise_comparisons if p["is_significant_05"]
        ][:10],
    }


def run_mann_whitney_with_cles_and_bootstrap(
    g1_vals: np.ndarray, g2_vals: np.ndarray, n_bootstrap: int = 1000, seed: int = 42
) -> Dict[str, Any]:
    """
    Mann-Whitney U test with Common Language Effect Size (CLES)
    and 1,000-iteration seeded bootstrap 95% confidence intervals.
    """
    g1 = np.asarray(g1_vals, dtype=float)
    g2 = np.asarray(g2_vals, dtype=float)
    n1, n2 = len(g1), len(g2)

    u_stat, p_val = stats.mannwhitneyu(g1, g2, alternative="two-sided")
    cles = u_stat / (n1 * n2) if (n1 * n2) > 0 else 0.5

    # Seeded bootstrap for CLES CI
    rng = np.random.default_rng(seed)
    boot_cles = []
    for _ in range(n_bootstrap):
        b1 = rng.choice(g1, size=min(n1, 500), replace=True)
        b2 = rng.choice(g2, size=min(n2, 500), replace=True)
        u_b, _ = stats.mannwhitneyu(b1, b2, alternative="two-sided")
        boot_cles.append(u_b / (len(b1) * len(b2)))

    ci_lower = float(np.percentile(boot_cles, 2.5))
    ci_upper = float(np.percentile(boot_cles, 97.5))

    return {
        "n1": int(n1),
        "n2": int(n2),
        "u_statistic": float(u_stat),
        "p_value": float(p_val),
        "common_language_effect_size": round(float(cles), 4),
        "bootstrap_ci_95": [round(ci_lower, 4), round(ci_upper, 4)],
        "g1_mean": round(float(np.mean(g1)), 2),
        "g2_mean": round(float(np.mean(g2)), 2),
        "g1_median": round(float(np.median(g1)), 2),
        "g2_median": round(float(np.median(g2)), 2),
    }


def run_gini_with_bootstrap_ci(
    values: np.ndarray, n_bootstrap: int = 1000, seed: int = 42
) -> Dict[str, Any]:
    """
    Calculates Gini coefficient of inequality with 1,000-iteration bootstrap 95% CI.
    G = sum_i sum_j |x_i - x_j| / (2 * n^2 * x_bar)
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[arr >= 0]
    n = len(arr)
    if n == 0 or np.sum(arr) == 0:
        return {
            "n_entities": int(n),
            "gini_coefficient": 0.0,
            "bootstrap_ci_95": [0.0, 0.0],
        }

    def _gini(a):
        s = np.sort(a)
        tot = float(np.sum(s))
        if len(s) == 0 or tot == 0.0:
            return 0.0
        idx = np.arange(1, len(s) + 1)
        return float((2.0 * np.sum(idx * s)) / (len(s) * tot) - (len(s) + 1.0) / len(s))

    point_gini = _gini(arr)

    rng = np.random.default_rng(seed)
    boot_ginis = []
    for _ in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        boot_ginis.append(_gini(sample))

    ci_low = float(np.percentile(boot_ginis, 2.5))
    ci_high = float(np.percentile(boot_ginis, 97.5))

    return {
        "n_entities": int(n),
        "gini_coefficient": round(point_gini, 4),
        "bootstrap_ci_95": [round(ci_low, 4), round(ci_high, 4)],
    }
