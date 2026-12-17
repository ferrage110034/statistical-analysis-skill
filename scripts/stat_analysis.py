#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stat_analysis.py — Statistical Analysis & Result Interpretation Skill

Reads a structured data table + data dictionary, performs:
  1. Descriptive statistics (n, mean, median, SD, IQR, quantiles, skewness, kurtosis)
  2. Assumption diagnostics (normality, homogeneity of variance, outliers)
  3. Inferential statistics (auto-method selection: t-test / ANOVA / Mann-Whitney / Kruskal-Wallis)
  4. Effect sizes with confidence intervals (Cohen's d, eta², epsilon², Cramér's V, r)
  5. Scientific interpretation in plain language
  6. Full audit trail for reproducibility

Works with numpy + pandas only (scipy optional, used if available).

Usage:
    python scripts/stat_analysis.py \
        --input <data_table> \
        --dictionary <data_dictionary> \
        --config <rule_config> \
        --out <output_dir>
"""

import argparse
import hashlib
import json
import os
import re
import sys
import traceback
import warnings
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

SCIPY_AVAILABLE = False
try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    pass

# ── Constants ──────────────────────────────────────────────────────────────

EFFECT_SIZE_THRESHOLDS = {
    "cohens_d": {"small": 0.2, "medium": 0.5, "large": 0.8},
    "eta_sq":   {"small": 0.01, "medium": 0.06, "large": 0.14},
    "epsilon_sq": {"small": 0.01, "medium": 0.06, "large": 0.14},
    "epsilon_squared": {"small": 0.01, "medium": 0.06, "large": 0.14},
    "eta_squared": {"small": 0.01, "medium": 0.06, "large": 0.14},
    "cramers_v": {"small": 0.1, "medium": 0.3, "large": 0.5},
    "r":        {"small": 0.1, "medium": 0.3, "large": 0.5},
}

MISSING_ENCODINGS = {"", " ", "-", "-999", "-9999", "na", "n/a", "<lod",
                     "nd", "not detected", "null", "none", "nan", ".", "?"}

CONFIDENCE_LEVEL = 0.95
ALPHA = 0.05

# ── Pure-numpy / pure-pandas statistical utilities (no scipy needed) ───────

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def is_missing(val: Any) -> bool:
    """True when a raw cell is blank or one of the configured missing codes.

    Comparison is case-insensitive because the set is stored lower-cased;
    the previous version compared a lower-cased value against mixed-case
    entries, so codes such as '<LOD' never matched.
    """
    if val is None:
        return True
    try:
        if isinstance(val, float) and np.isnan(val):
            return True
    except Exception:
        pass
    return str(val).strip().lower() in MISSING_ENCODINGS

def to_numeric(series: pd.Series) -> Tuple[pd.Series, int]:
    """Convert series to numeric, treating missing codes as NaN.

    Missing codes from MISSING_ENCODINGS (e.g. -999, '<LOD') are mapped to NaN
    *before* numeric coercion. Without this step a sentinel such as -999 would
    be parsed as a genuine observation and corrupt every mean and variance.
    The second return value counts cells that were unparseable rather than
    explicitly coded missing.
    """
    raw = series.astype(str).str.strip()
    encoded_missing = raw.str.lower().isin(MISSING_ENCODINGS)
    numeric = pd.to_numeric(raw.where(~encoded_missing), errors="coerce")
    unparseable = int(numeric.isna().sum() - encoded_missing.sum())
    return numeric, max(0, unparseable)

def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Compute Cohen's d with pooled standard deviation."""
    n1, n2 = len(group1), len(group2)
    if n1 == 0 or n2 == 0:
        return np.nan
    var1, var2 = np.nanvar(group1, ddof=1), np.nanvar(group2, ddof=1)
    if np.isnan(var1) or np.isnan(var2):
        return np.nan
    pooled_sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_sd == 0:
        return 0.0
    return (np.nanmean(group1) - np.nanmean(group2)) / pooled_sd

def eta_squared(group_col: str, data: pd.DataFrame, groups: List[str]) -> float:
    """Compute eta² (proportion of variance explained by group membership)."""
    overall_mean = data[group_col].mean()
    ss_total = np.nansum((data[group_col] - overall_mean) ** 2)
    if ss_total == 0:
        return 0.0
    ss_between = 0.0
    for g in groups:
        subgroup = data[data["_group"] == g][group_col]
        ss_between += len(subgroup) * (subgroup.mean() - overall_mean) ** 2
    return ss_between / ss_total

def epsilon_squared(group_col: str, data: pd.DataFrame, groups: List[str],
                     k: int, n: int) -> float:
    """Compute epsilon² (adjusted eta² for sample size)."""
    eta = eta_squared(group_col, data, groups)
    df_between = k - 1
    df_total = n - 1
    if df_total == 0 or np.isnan(eta):
        return np.nan
    return (df_total / df_between) * ((eta - df_between / df_total) if eta >= df_between / df_total else 0)

def cramers_v(confusion_matrix: np.ndarray) -> float:
    """Compute Cramér's V for categorical association (pure numpy)."""
    n = confusion_matrix.sum()
    if n == 0:
        return np.nan
    min_dim = min(confusion_matrix.shape) - 1
    if min_dim <= 0:
        return np.nan
    # Chi-square statistic
    row_sums = confusion_matrix.sum(axis=1, dtype=float)
    col_sums = confusion_matrix.sum(axis=0, dtype=float)
    total = float(n)
    expected = np.outer(row_sums, col_sums) / total
    # Avoid division by zero
    expected = np.where(expected == 0, 1e-10, expected)
    chi2 = np.sum((confusion_matrix.astype(float) - expected) ** 2 / expected)
    v2 = (chi2 / total) / min_dim
    if v2 < 0:
        return 0.0
    return np.sqrt(v2)

def mean_confidence_interval(data: np.ndarray, confidence: float = 0.95) -> Dict[str, float]:
    """Compute mean and CI using t-distribution (approximated without scipy)."""
    data = data[~np.isnan(data)]
    n = len(data)
    if n < 2:
        return {"mean": np.nanmean(data) if n == 1 else np.nan,
                "ci_lower": np.nan, "ci_upper": np.nan, "se": np.nan}
    mean = np.mean(data)
    sd = np.std(data, ddof=1)
    se = sd / np.sqrt(n)
    # t critical value approximation (Welch-Satterthwaite style, sufficient for reporting)
    t_crit = _t_critical(n - 1, confidence)
    h = se * t_crit
    return {"mean": float(mean), "ci_lower": float(mean - h), "ci_upper": float(mean + h), "se": float(se)}

def _t_critical(df: float, confidence: float = 0.95) -> float:
    """Two-sided t critical value obtained by inverting the exact CDF.

    The Cornish-Fisher expansion used previously is an asymptotic series in
    1/df; at df<=5 it returns values that are visibly too small (e.g. it gives
    ~2.0 where the true t(0.975, df=5) is 2.571), producing confidence
    intervals that are too narrow. A bracketing root-find on _t_cdf avoids that.
    """
    if df <= 0:
        return _norm_ppf((1 + confidence) / 2)
    target = (1 + confidence) / 2
    lo, hi = 0.0, 1.0
    while _t_cdf(hi, df) < target and hi < 1e6:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_cdf(mid, df) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)

def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (bisection on erf-based CDF; robust and exact enough)."""
    if p <= 0.0:
        return -np.inf
    if p >= 1.0:
        return np.inf
    if p == 0.5:
        return 0.0
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)

def skewness(data: np.ndarray) -> float:
    """Bias-corrected sample skewness (Fisher-Pearson G1).

    g1 = m3 / m2**1.5 uses the *biased* second central moment, so the same n
    appears in numerator and denominator; the earlier version divided by the
    ddof=1 standard deviation instead, which mixes conventions and inflates
    the estimate by roughly sqrt(n/(n-1))**3.
    """
    data = data[~np.isnan(data)]
    n = len(data)
    if n < 3:
        return np.nan
    mean = np.mean(data)
    m2 = np.mean((data - mean) ** 2)
    if m2 == 0:
        return 0.0
    m3 = np.mean((data - mean) ** 3)
    g1 = m3 / (m2 ** 1.5)
    return float(np.sqrt(n * (n - 1)) / (n - 2) * g1)

def kurtosis(data: np.ndarray) -> float:
    """Bias-corrected sample excess kurtosis (Fisher G2)."""
    data = data[~np.isnan(data)]
    n = len(data)
    if n < 4:
        return np.nan
    mean = np.mean(data)
    m2 = np.mean((data - mean) ** 2)
    if m2 == 0:
        return 0.0
    m4 = np.mean((data - mean) ** 4)
    g2 = m4 / (m2 ** 2) - 3.0
    return float(((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6))

def mannwhitneyu(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Mann-Whitney U with tie-corrected normal approximation.

    Returns (U, two-sided p, U1). U is the conservative min(U1,U2) as reported
    by convention; U1 is returned separately because the rank-biserial effect
    size needs the *directional* value (U1 for the first group). Using the
    minimum for the effect size would force every result to a positive sign.

    Tie correction: variance is reduced by sum(t^3 - t)/(N(N-1)) as required by
    the standard normal approximation; without it p-values are too small when
    the response variable is discrete or heavily rounded.
    """
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return np.nan, np.nan, np.nan
    combined = np.concatenate([x, y])
    ranks = stats_rankdata(combined)
    u1 = float(np.sum(ranks[:n1]) - n1 * (n1 + 1) / 2)
    u2 = float(n1 * n2 - u1)
    u = min(u1, u2)

    n = n1 + n2
    _, counts = np.unique(combined, return_counts=True)
    tie_term = float(np.sum(counts ** 3 - counts)) / (n * (n - 1)) if n > 1 else 0.0
    var_u = (n1 * n2 / 12.0) * ((n + 1) - tie_term)
    if var_u <= 0:
        return u, 1.0, u1
    # Continuity correction: |U - E[U]| shrinks by 0.5 before standardising.
    z = (abs(u - n1 * n2 / 2.0) - 0.5) / math.sqrt(var_u)
    p = 2 * (1 - _norm_cdf(max(0.0, z)))
    return u, float(min(1.0, p)), u1

def stats_rankdata(data: np.ndarray) -> np.ndarray:
    """Rank data with average ties (pure numpy)."""
    sorter = np.argsort(data, kind='mergesort')
    inv = np.empty(sorter.size, dtype=np.intp)
    np.put_along_axis(inv, sorter, np.arange(sorter.size, dtype=np.intp), axis=None)
    sorted_data = data[sorter]
    # Identify ties
    diff = np.concatenate(([True], sorted_data[1:] != sorted_data[:-1]))
    unique = np.concatenate((np.where(diff)[0], [len(sorted_data)]))
    ranks = np.empty(len(data), dtype=float)
    for i in range(len(unique) - 1):
        start, end = unique[i], unique[i+1]
        if end - start > 1:
            # Average rank for ties
            ranks[start:end] = np.mean(np.arange(start + 1, end + 1))
        else:
            ranks[start] = start + 1
    return ranks[inv]

def _norm_cdf(x: float) -> float:
    """Standard normal CDF (approximation)."""
    return 0.5 * (1 + math.erf(x / np.sqrt(2)))

def ttest_ind(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, str]:
    """Two-sample t-test, Welch by default, pooled when variances look equal.

    Returns (t, p, df, variant). Welch is the safer default: it keeps the
    nominal error rate when group sizes or variances differ, whereas the pooled
    (Student) form assumes equal variances. A Levene-style check (variance ratio
    with a generous threshold) decides which variant to report, and the choice is
    surfaced in the return value so it can be written into the audit trail.
    """
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return np.nan, np.nan, np.nan, "insufficient"
    mean1, mean2 = float(np.mean(x)), float(np.mean(y))
    var1, var2 = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    if var1 == 0 and var2 == 0:
        return 0.0, 1.0, float(n1 + n2 - 2), "degenerate"

    # Variance-ratio gate for the pooled form (max/min <= 4 is the usual
    # rule of thumb before Student's becomes unreliable).
    hi, lo = max(var1, var2), min(var1, var2)
    equal_var = lo > 0 and (hi / lo) <= 4.0

    if equal_var:
        pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
        se = math.sqrt(pooled_var * (1 / n1 + 1 / n2))
        df = n1 + n2 - 2
        variant = "student_pooled"
    else:
        se = math.sqrt(var1 / n1 + var2 / n2)
        if se == 0:
            return 0.0, 1.0, float(n1 + n2 - 2), "degenerate"
        num = (var1 / n1 + var2 / n2) ** 2
        den = (var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1)
        df = num / den if den > 0 else n1 + n2 - 2
        variant = "welch"

    if se == 0:
        return 0.0, 1.0, float(df), "degenerate"
    t = (mean1 - mean2) / se
    p = 2 * (1 - _t_cdf(abs(t), df))
    return float(t), float(min(1.0, p)), float(df), variant

def _anova_f(arrays):
    """One-way ANOVA F statistic (pure numpy)."""
    arrays = [a[~np.isnan(a)] for a in arrays if len(a) > 0]
    k = len(arrays)
    n = sum(len(a) for a in arrays)
    if k < 2 or n <= k:
        return np.nan, np.nan
    grand = np.concatenate(arrays).mean()
    ss_between = sum(len(a) * (a.mean() - grand) ** 2 for a in arrays)
    ss_within = sum(((a - a.mean()) ** 2).sum() for a in arrays)
    df_b, df_w = k - 1, n - k
    if ss_within == 0 or df_w == 0:
        return np.nan, np.nan
    ms_b, ms_w = ss_between / df_b, ss_within / df_w
    f = ms_b / ms_w
    # p-value via F CDF approximation using the normal approximation of log(F)
    p = _f_sf(f, df_b, df_w)
    return float(f), float(p)

def _f_sf(f, df1, df2):
    """Approximate upper-tail probability of the F distribution."""
    if f <= 0 or df1 <= 0 or df2 <= 0:
        return np.nan
    # Use the relationship with the beta distribution: P(F > f) = I_{df2/(df2+df1 f)}(df2/2, df1/2)
    x = df2 / (df2 + df1 * f)
    try:
        return float(_incbeta(df2 / 2.0, df1 / 2.0, x))
    except Exception:
        # Wilson-Hilferty normal approximation fallback
        z = ((f ** (1/3)) * (1 - 2/(9*df2)) - (1 - 2/(9*df1))) / max(1e-9, np.sqrt(2/(9*df1) + 2/(9*df2)))
        return float(1 - _norm_cdf(z))

def _kruskal_h(arrays):
    """Kruskal-Wallis H statistic (pure numpy) with tie correction.

    H = 12/(N(N+1)) * sum(R_i^2/n_i) - 3(N+1) assumes no ties. When the response
    is ordinal, rounded, or contains repeated values the statistic must be
    divided by (1 - sum(t^3-t)/(N^3-N)); omitting the correction inflates H and
    makes p too small.
    """
    arrays = [a[~np.isnan(a)] for a in arrays if len(a) > 1]
    k = len(arrays)
    n = sum(len(a) for a in arrays)
    if k < 2 or n <= k:
        return np.nan, np.nan
    combined = np.concatenate(arrays)
    ranks = stats_rankdata(combined)
    idx = 0
    h = 0.0
    for a in arrays:
        r = ranks[idx:idx + len(a)]
        idx += len(a)
        h += 12.0 / (n * (n + 1)) * (r.sum() ** 2) / len(a)
    h -= 3 * (n + 1)

    _, counts = np.unique(combined, return_counts=True)
    tie_sum = float(np.sum(counts ** 3 - counts))
    denom = float(n ** 3 - n)
    if denom > 0 and tie_sum > 0:
        correction = 1.0 - tie_sum / denom
        if correction > 0:
            h /= correction

    p = _chi2_sf(h, k - 1)
    return float(max(0.0, h)), float(p)

def _chi2_sf(x, df):
    """Upper-tail probability of the chi-square distribution.

    Uses the regularized upper incomplete gamma Q(df/2, x/2), which is exact.
    The Wilson-Hilferty cube-root normal approximation used previously is only
    reliable for df >~ 30; at df=2,3 it can misstate p-values by a factor of
    several, and Kruskal-Wallis routinely runs at df=2.
    """
    if df <= 0:
        return 1.0
    if x <= 0:
        return 1.0
    return float(_gammaincc(df / 2.0, x / 2.0))

def _gammaincc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x)."""
    if x <= 0:
        return 1.0
    if x < a + 1.0:
        # Series expansion for P(a, x), then Q = 1 - P
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        p = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return float(max(0.0, min(1.0, 1.0 - p)))
    # Continued fraction (Lentz) for Q(a, x)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return float(max(0.0, min(1.0, q)))

def _incbeta(a, b, x):
    """Regularized incomplete beta (continued fraction, Lentz)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta)
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1 - x) / b

def _betacf(a, b, x, max_iter=200, eps=1e-9):
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def median_iqr(data: np.ndarray) -> Dict[str, float]:
    """Compute median and interquartile range."""
    data = data[~np.isnan(data)]
    if len(data) == 0:
        return {"median": np.nan, "q25": np.nan, "q75": np.nan, "iqr": np.nan}
    q25, q75 = np.percentile(data, [25, 75])
    return {"median": float(np.median(data)), "q25": float(q25),
            "q75": float(q75), "iqr": float(q75 - q25)}

def _t_cdf(t: float, df: float) -> float:
    """Exact Student-t CDF via the regularized incomplete beta function.

    The previous implementation scaled t by sqrt(df/(df-2)) and pushed it
    through a normal CDF. That is not a t distribution: for df=5 it understates
    the tail by a wide margin, which turns genuinely non-significant results
    into "p<0.05". The identity
        P(T <= t) = 1 - 0.5 * I_{df/(df+t^2)}(df/2, 1/2)   (t >= 0)
    is exact, and _incbeta already provides I_x(a,b).
    """
    if df <= 0:
        return _norm_cdf(t)
    x = df / (df + t * t)
    tail = 0.5 * _incbeta(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0 else tail

# ── Main analysis class ────────────────────────────────────────────────────

class StatisticalAnalyzer:
    def __init__(self, data_path: str, dict_path: str, config_path: Optional[str],
                 out_dir: str, case_id: str):
        self.data_path = data_path
        self.dict_path = dict_path
        self.config_path = config_path
        self.out_dir = out_dir
        self.case_id = case_id
        self.df: Optional[pd.DataFrame] = None
        self.dictionary: Dict[str, Any] = {}
        self.config: Dict[str, Any] = {}
        self.results: Dict[str, Any] = {}
        self.audit_log: List[Dict[str, Any]] = []
        self._contract: Dict[str, Any] = {}
        self._output_contract: Dict[str, Any] = {}
        self._contract_loader()
        self._load_inputs()

    def _contract_loader(self):
        """Read the case manifest named by --contract into self._contract.

        Called before the data is loaded so every stage sees one design. A
        missing or malformed manifest is not fatal: a case may legitimately ship
        only a table and a dictionary, in which case the contract stays empty and
        each rule falls back to its evidence-based path and says so in the audit
        trail.
        """
        path = getattr(self, "contract_path", None)
        if not path:
            return
        if not os.path.exists(path):
            self._log_audit("input", "load_contract",
                            {"status": "missing", "path": os.path.basename(path)})
            return
        try:
            with open(path, encoding="utf-8") as f:
                case = json.load(f)
            if not isinstance(case, dict):
                raise ValueError("contract is not a JSON object")
            self._contract = case
            # The platform hands the manifest in as /input/case.json and expects
            # result.json to cover every field its output_contract declares.
            # Read it here, once, so a changed contract changes the output instead
            # of drifting against a list hard-coded in this script.
            self._output_contract = case.get("output_contract") or {}
            self._log_audit("input", "load_contract", {
                "status": "ok", "path": os.path.basename(path),
                "response": case.get("response"),
                "factor": case.get("factor"),
                "table": (case.get("dataset") or {}).get("table"),
                "question": case.get("question"),
                "output_contract_fields": self._contract_required_fields(),
            })
        except Exception as e:
            self._contract = {}
            self._output_contract = {}
            self._log_audit("input", "load_contract",
                            {"status": "error", "reason": str(e)})

    def _contract_required_fields(self) -> List[str]:
        """Field names the platform's output_contract requires.

        Real manifests spell the contract three ways: a mapping of field name to
        description, a mapping carrying an explicit ``required_fields`` list, or
        a bare list. All three are accepted; an unrecognised shape yields an
        empty list rather than a guess.
        """
        oc = getattr(self, "_output_contract", None)
        names: List[str] = []
        if isinstance(oc, dict):
            for key in ("required_fields", "fields", "required", "outputs"):
                value = oc.get(key)
                if isinstance(value, list) and value:
                    names = [str(x).strip() for x in value if str(x).strip()]
                    break
            else:
                names = [str(k).strip() for k in oc.keys()
                         if str(k).strip() and str(k).strip().lower() not in
                         ("required_fields", "fields", "required", "outputs",
                          "description", "notes")]
        elif isinstance(oc, list):
            names = [str(x).strip() for x in oc if str(x).strip()]
        ordered: List[str] = []
        seen = set()
        for name in names:
            if name not in seen:
                seen.add(name)
                ordered.append(name)
        return ordered

    @staticmethod
    def _sha256_file(path: Optional[str]) -> Optional[str]:
        if not path:
            return None
        try:
            digest = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 16), b""):
                    digest.update(chunk)
            return digest.hexdigest()
        except OSError:
            return None

    def _build_sources(self) -> List[Dict[str, Any]]:
        """Provenance for every input actually read, with a content hash."""
        sources: List[Dict[str, Any]] = []
        for role, path in (("data", self.data_path),
                           ("dictionary", self.dict_path),
                           ("contract", getattr(self, "contract_path", None))):
            if not path:
                continue
            entry: Dict[str, Any] = {
                "role": role,
                "path": os.path.abspath(path),
                "name": os.path.basename(path),
            }
            digest = self._sha256_file(path)
            if digest:
                entry["sha256"] = digest
            sources.append(entry)
        return sources

    def _build_evidence(self) -> List[Dict[str, Any]]:
        """Pointers to the artefacts that let another person re-check the run."""
        return [
            {"kind": "assumption_diagnostics",
             "path": f"diagnostics/{self.case_id}_assumptions.json"},
            {"kind": "interpretation",
             "path": f"interpretation/{self.case_id}_interpretation.md"},
            {"kind": "audit_log", "path": f"audit/{self.case_id}_audit.jsonl"},
            {"kind": "summary_report", "path": "report.md"},
        ]

    def _build_change_log(self, desc_stats: Dict[str, Any],
                          duplicates: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Every data change made before analysis, stated rather than silent."""
        changes: List[Dict[str, Any]] = []
        for col, stats in (desc_stats.get("summary") or {}).items():
            if stats.get("type") != "numeric":
                continue
            if stats.get("n_missing"):
                changes.append({
                    "field": col, "action": "missing_codes_to_nan",
                    "count": int(stats["n_missing"]),
                    "detail": "declared missing codes became NaN before any statistic; "
                              "they are excluded from n, centre, spread and tests, not treated as 0",
                })
            if stats.get("n_out_of_range"):
                changes.append({
                    "field": col, "action": "excluded_out_of_physical_range",
                    "count": int(stats["n_out_of_range"]),
                    "detail": "readings outside the dictionary's declared range were excluded "
                              "from the analysis sample and reported, not silently kept",
                })
            if stats.get("n_unparseable"):
                changes.append({
                    "field": col, "action": "unparseable_cell_to_nan",
                    "count": int(stats["n_unparseable"]),
                    "detail": "cells that could not be parsed as numbers were counted as missing",
                })
        if (duplicates or {}).get("duplicate_rows"):
            changes.append({
                "action": "duplicate_records_flagged",
                "count": int(duplicates["duplicate_rows"]),
                "detail": "rows sharing the declared primary key were reported; "
                          "no row was deleted without an explicit rule",
            })
        return changes

    def _build_main_result(self, inference: Dict[str, Any],
                           effect_sizes: Dict[str, Any]) -> Dict[str, Any]:
        test = inference.get("test") or {}
        effect = None
        for name, payload in (effect_sizes or {}).items():
            if isinstance(payload, dict):
                effect = {"name": name, "value": payload.get("value"),
                          "interpretation": payload.get("interpretation")}
                break
        selection = inference.get("method_selection") or {}
        return {
            "design": inference.get("design"),
            "method": (selection.get("chosen_method") or selection.get("selected")
                       or selection.get("method")),
            "test_type": test.get("type"),
            "statistic": test.get("statistic"),
            "p_value": test.get("p_value"),
            "significant": (inference.get("significance") or {}).get("significant"),
            "effect_size": effect,
        }

    def _build_provenance(self) -> Dict[str, Any]:
        script = os.path.abspath(__file__)
        return {
            "skill": "statistical-analysis-interpreter",
            "skill_version": "1.3.0",
            "script": os.path.basename(script),
            "script_sha256": self._sha256_file(script),
            "python": sys.version.split()[0],
            "numpy": getattr(np, "__version__", None),
            "pandas": getattr(pd, "__version__", None),
            "scipy_available": bool(SCIPY_AVAILABLE),
        }

    def _enforce_output_contract(self) -> Dict[str, Any]:
        """Make result.json cover every field the case's output_contract names.

        The contract is authoritative, so a field it declares must be a top-level
        key. Presence is *computed*, never asserted: fields this pipeline cannot
        supply stay as explicit nulls and are listed as missing.
        """
        required = self._contract_required_fields()
        aliases = {
            "uncertainty": "uncertainties",
            "limitations": "uncertainties",
            "generated": "generated_at",
            "timestamp": "generated_at",
            "summary": "main_result",
            "result": "main_result",
        }
        present: List[str] = []
        missing: List[str] = []
        for name in required:
            if self.results.get(name) is not None:
                present.append(name)
                continue
            target = aliases.get(name, name)
            if self.results.get(target) is not None:
                self.results[name] = self.results[target]
                present.append(name)
                continue
            self.results[name] = None
            missing.append(name)
        self.results["output_contract"] = {
            "source": os.path.basename(getattr(self, "contract_path", "") or "")
                      or "case.json",
            "required_fields": required,
            "present_fields": present,
            "missing_fields": missing,
            "all_present": len(missing) == 0,
        }
        return self.results["output_contract"]

    def _log_audit(self, step: str, action: str, details: Dict[str, Any]):
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step, "action": action, "details": details,
            "case_id": self.case_id,
        }
        self.audit_log.append(entry)

    def _load_inputs(self):
        """Load data table, dictionary, and config."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data table not found: {self.data_path}")
        ext = os.path.splitext(self.data_path)[1].lower()
        try:
            if ext in (".csv", ".tsv"):
                sep = "\t" if ext == ".tsv" else ","
                self.df = pd.read_csv(self.data_path, sep=sep, dtype=str, keep_default_na=False)
            elif ext in (".xlsx", ".xls"):
                self.df = pd.read_excel(self.data_path, dtype=str, keep_default_na=False)
            elif ext == ".json":
                raw = pd.read_json(self.data_path, dtype=str)
                self.df = raw if not raw.empty else pd.DataFrame()
            elif ext in (".db", ".sqlite", ".sqlite3"):
                import sqlite3
                con = sqlite3.connect(self.data_path)
                try:
                    cur = con.cursor()
                    tables = [r[0] for r in cur.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' "
                        "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
                    if not tables:
                        raise ValueError("database exposes no user tables")
                    wanted = (getattr(self, "db_table", None)
                              or (self._contract.get("dataset") or {}).get("table"))
                    if wanted:
                        if wanted not in tables:
                            raise ValueError(
                                f"declared table {wanted!r} absent; have {tables}")
                        table = wanted
                    else:
                        # The largest table is the data table; sqlite bookkeeping
                        # tables are already excluded above.
                        table = max(
                            tables,
                            key=lambda t: cur.execute(
                                f'SELECT COUNT(*) FROM "{t}"').fetchone()[0])
                    cur.execute(f'SELECT * FROM "{table}"')
                    cols = [d[0] for d in cur.description]
                    rows = cur.fetchall()
                finally:
                    con.close()
                # SQLite yields None for NULL; keep it as an empty cell so the
                # missing-code rules treat it like a blank in a CSV export.
                frame = pd.DataFrame(rows, columns=cols)
                self.df = frame.astype(object).where(frame.notna(), "").astype(str)
                self.source_kind = f"sqlite:{table}"
                self.source_tables = tables
                self.source_table_used = table
                self.source_columns = cols
            else:
                raise ValueError(f"Unsupported file type: {ext}")
        except Exception as e:
            raise ValueError(f"Failed to parse data table: {e}")

        # Provenance is part of the deliverable: a reader must be able to see that a
        # database was opened as a database and which table served the analysis.
        _ext = os.path.splitext(self.data_path)[1].lower()
        _kind = getattr(self, "source_kind", None) or (
            "csv" if _ext in (".csv", ".tsv") else
            "excel" if _ext in (".xlsx", ".xls") else
            "json" if _ext == ".json" else "unknown")
        _details = {
            "rows": len(self.df), "columns": list(self.df.columns),
            "file": os.path.basename(self.data_path),
            "status": "ok" if len(self.df) > 0 else "empty",
            "source_kind": _kind,
        }
        if getattr(self, "source_table_used", None):
            _details["source_table"] = self.source_table_used
        if getattr(self, "source_tables", None):
            _details["source_tables"] = list(self.source_tables)
        self._log_audit("input", "load_table", _details)

        if not os.path.exists(self.dict_path):
            raise FileNotFoundError(f"Dictionary not found: {self.dict_path}")
        try:
            with open(self.dict_path, "r", encoding="utf-8") as f:
                content = f.read()
            if self.dict_path.endswith(".json"):
                self.dictionary = json.loads(content)
            else:
                self.dictionary = {"fields": self._parse_simple_dict(content)}
        except Exception as e:
            raise ValueError(f"Failed to parse dictionary: {e}")

        self._log_audit("input", "load_dictionary", {
            "fields_count": len(self.dictionary.get("fields", {})),
            "status": "ok"
        })

        if self.config_path and os.path.exists(self.config_path):
            try:
                import yaml
                with open(self.config_path, "r", encoding="utf-8") as f:
                    self.config = yaml.safe_load(f) or {}
            except ImportError:
                self.config = self._parse_simple_yaml(open(self.config_path, encoding="utf-8").read())
            except Exception:
                self.config = {}

        self._log_audit("input", "load_config", {
            "confidence_level": self.config.get("confidence_level", CONFIDENCE_LEVEL),
            "correction": self.config.get("multiple_comparison_correction", "holm"),
            "status": "ok" if self.config else "default"
        })

    # Header aliases for Markdown data dictionaries. A dictionary column is
    # mapped to an internal field attribute using these names (case-insensitive,
    # matched after normalising whitespace and separators).
    _DICT_HEADER_ALIASES = {
        "semantic": ("语义", "字段语义", "含义", "semantic", "meaning", "description"),
        "unit": ("单位", "unit", "units"),
        "physical_limits": ("合法取值范围", "取值范围", "物理上下限", "范围",
                            "physical_limits", "bounds", "range", "limits"),
        "allow_zero": ("是否允许为 0", "是否允许为零", "允许为0", "允许为零",
                       "allow_zero", "allows_zero", "allowzero"),
        "type": ("类型", "type", "dtype"),
        "missing_code": ("缺失编码", "missing_code", "missing", "missing_codes"),
        "primary_key": ("主键", "primary_key", "is_key"),
        "detection_limit": ("检出限", "detection_limit", "lod"),
        "note": ("备注", "note", "comment", "remarks"),
    }

    @staticmethod
    def _norm_header(h: str) -> str:
        return re.sub(r"[\s_/*`]+", "", str(h)).lower()

    @classmethod
    def _map_dict_header(cls, header: str) -> Optional[str]:
        key = cls._norm_header(header)
        if not key:
            return None
        for attr, aliases in cls._DICT_HEADER_ALIASES.items():
            for a in aliases:
                if cls._norm_header(a) == key:
                    return attr
        return None

    @staticmethod
    def _parse_limit_cell(cell: str):
        """Turn a limits cell such as `[0, 100]` / `0~100` / `0-100` into a pair.

        Returns (lower, upper) with None for any side that is absent or
        unparseable. Deliberately conservative: a cell that does not clearly
        express a numeric interval is ignored rather than guessed, because a
        wrong physical range would relabel legitimate observations as invalid.
        """
        if cell is None:
            return None, None
        text = str(cell).strip()
        if not text or text in {"-", "—", "–", "无", "none", "null", "N/A", "n/a"}:
            return None, None
        nums = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
        if len(nums) == 1:
            # A single value is ambiguous (min or max?), so do not use it.
            return None, None
        if len(nums) < 2:
            return None, None
        try:
            lo, hi = float(nums[0]), float(nums[1])
        except ValueError:
            return None, None
        if lo > hi:
            lo, hi = hi, lo
        return lo, hi

    @staticmethod
    def _parse_bool_cell(cell: str):
        if cell is None:
            return None
        t = str(cell).strip().lower()
        if t in {"true", "yes", "y", "1", "是", "允许", "可以"}:
            return True
        if t in {"false", "no", "n", "0", "否", "不允许", "不可以", "禁止"}:
            return False
        return None

    def _parse_simple_dict(self, text: str) -> Dict[str, Any]:
        """Parse a Markdown data dictionary into per-field attribute records.

        The previous implementation assumed `| field | semantic |` and dropped
        every other column. Data dictionaries in this domain routinely carry the
        unit, the plausible physical range, the missing codes and an
        allow-zero flag, and those are precisely the inputs the task says to
        read before deciding anything. Columns are therefore matched by header
        name through `_DICT_HEADER_ALIASES`, and unrecognised columns are kept
        verbatim under their original header so nothing is lost.
        """
        lines = [ln.strip() for ln in text.splitlines()]

        # Locate Markdown table blocks and their header row.
        fields: Dict[str, Any] = {}
        i = 0
        n = len(lines)
        while i < n:
            if not lines[i].startswith("|"):
                i += 1
                continue
            block = []
            while i < n and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            if len(block) < 2:
                continue

            def cells(row):
                return [c.strip() for c in row.strip().strip("|").split("|")]

            header = cells(block[0])
            # A separator row is made of dashes/colons only.
            body_start = 1
            if body_start < len(block):
                sep = cells(block[body_start])
                if sep and all(re.fullmatch(r":?-{1,}:?", c or "-") for c in sep):
                    body_start = 2

            mapped = [self._map_dict_header(h) for h in header]
            field_idx = None
            for idx, h in enumerate(header):
                if self._norm_header(h) in {"字段名", "字段", "name", "field", "column", "列名"}:
                    field_idx = idx
                    break
            if field_idx is None:
                # Fall back to the first column when the header is unrecognised.
                field_idx = 0
            # If this table has no semantic/limit information at all, skip it.
            if not any(mapped):
                continue

            for row in block[body_start:]:
                parts = cells(row)
                if len(parts) <= field_idx:
                    continue
                name = parts[field_idx]
                if not name or self._norm_header(name) in {"字段名", "name", "field"}:
                    continue
                rec: Dict[str, Any] = {}
                extra: Dict[str, str] = {}
                for idx, attr in enumerate(mapped):
                    if idx == field_idx or idx >= len(parts):
                        continue
                    val = parts[idx]
                    if attr is None:
                        if val:
                            extra[header[idx]] = val
                    elif attr == "physical_limits":
                        lo, hi = self._parse_limit_cell(val)
                        if lo is not None or hi is not None:
                            rec["physical_limits"] = [lo, hi]
                    elif attr == "allow_zero":
                        b = self._parse_bool_cell(val)
                        if b is not None:
                            rec["allow_zero"] = b
                    elif attr == "missing_code":
                        if val and val not in {"-", "—", "无", "none"}:
                            codes = [c.strip().strip('"\'') for c in re.split(r"[,;/、]", val)]
                            rec["missing_code"] = [c for c in codes if c]
                    elif attr == "primary_key":
                        b = self._parse_bool_cell(val)
                        if b is not None:
                            rec["primary_key"] = b
                    else:
                        if val:
                            rec[attr] = val
                if extra:
                    rec["extra_columns"] = extra
                fields[name] = rec
        return fields

    def _parse_simple_yaml(self, text: str) -> Dict[str, Any]:
        cfg = {}
        for line in text.splitlines():
            if ":" in line and not line.startswith(" "):
                k, v = line.split(":", 1)
                cfg[k.strip()] = v.strip()
        return cfg

    def _get_field_info(self, col: str) -> Dict[str, Any]:
        fields = self.dictionary.get("fields", {})
        if col in fields:
            return fields[col]
        for k, v in fields.items():
            if k.lower() == col.lower():
                return v
        return {}

    def analyze(self) -> Dict[str, Any]:
        """Run the full analysis pipeline."""
        ensure_dir(os.path.join(self.out_dir, "diagnostics"))
        ensure_dir(os.path.join(self.out_dir, "interpretation"))
        ensure_dir(os.path.join(self.out_dir, "audit"))

        pipeline_start = datetime.now(timezone.utc).isoformat()
        self._log_audit("pipeline", "start", {"config": self.config})

        desc_stats = self._compute_descriptives()
        self._descr_cache = desc_stats.get("summary", {})
        self._log_audit("analysis", "descriptives", desc_stats["summary"])

        diagnostics = self._run_diagnostics(desc_stats)
        self._log_audit("analysis", "diagnostics", diagnostics["summary"])

        duplicates = self._detect_duplicates()
        self._log_audit("analysis", "duplicates", duplicates)

        inference = self._run_inference(diagnostics)
        self._log_audit("analysis", "inference", inference)

        effect_sizes = self._compute_effect_sizes(inference, diagnostics)
        self._log_audit("analysis", "effect_sizes", effect_sizes)

        # Populate results BEFORE generating interpretation, because
        # _generate_interpretation reads self.results for descriptive/diagnostic sections.
        # An empty table or one with no usable numeric column is a degraded run,
        # not a success; the SKILL contract promises a `warning` status so callers
        # can branch on it instead of trusting an empty result set.
        n_numeric = len(desc_stats.get("numeric_columns", []))
        if len(self.df) == 0:
            run_status = "warning"
            run_status_reason = "empty_table"
        elif n_numeric == 0:
            run_status = "warning"
            run_status_reason = "no_numeric_columns"
        else:
            run_status = "success"
            run_status_reason = None

        uncertainties = self._compile_uncertainties(diagnostics, inference)
        notes: List[str] = []
        if not SCIPY_AVAILABLE:
            notes.append("SciPy is unavailable; normality uses the documented heuristic "
                         "(skewness/kurtosis plus a separated-mode check) and is labelled as such.")
        if duplicates.get("status") != "ok":
            notes.append("Duplicate records were not assessed: "
                         + str(duplicates.get("status")))
        if run_status != "success":
            notes.append(f"Degraded run: {run_status_reason}.")

        self.results = {
            "case_id": self.case_id,
            "input_file": os.path.basename(self.data_path),
            "input_rows": len(self.df),
            "input_columns": list(self.df.columns),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "started_at": pipeline_start,
            "status": run_status,
            "status_reason": run_status_reason,
            "scipy_available": SCIPY_AVAILABLE,
            "descriptive_statistics": desc_stats,
            "assumption_diagnostics": diagnostics,
            "inferential_statistics": inference,
            "effect_sizes": effect_sizes,
            "uncertainties": uncertainties,
            "uncertainty": uncertainties,
            "data_quality": {"duplicates": duplicates},
            "sources": self._build_sources(),
            "evidence": self._build_evidence(),
            "change_log": self._build_change_log(desc_stats, duplicates),
            "main_result": self._build_main_result(inference, effect_sizes),
            "notes": notes,
            "provenance": self._build_provenance(),
            "audit_trail": self.audit_log,
        }

        interpretation = self._generate_interpretation(inference, effect_sizes, diagnostics)
        self.results["interpretation"] = interpretation

        # The platform's output_contract decides which top-level fields result.json
        # must carry. Enforce it after every field above exists, before writing.
        self._enforce_output_contract()
        self._write_outputs(interpretation)

        self._log_audit("pipeline", "complete", {
            "status": "success",
            "outputs": ["result.json", "diagnostics/", "interpretation/", "audit/", "report.md"]
        })
        return self.results

    def _compute_descriptives(self) -> Dict[str, Any]:
        summary = {}
        numeric_cols = []
        categorical_cols = []
        total_rows = len(self.df)

        for col in self.df.columns:
            numeric_series, unparseable = to_numeric(self.df[col])
            valid = numeric_series.dropna()

            # A column counts as numeric only if it is *mostly* numeric. A text
            # column with a few stray numbers (e.g. IDs, notes containing digits)
            # would otherwise be reported with a mean of the few parseable cells.
            parse_ratio = (len(valid) / total_rows) if total_rows else 0.0
            is_numeric_col = (
                total_rows > 0
                and len(valid) >= 2
                and self._column_numeric_ratio(col) >= 0.9
            )

            if is_numeric_col:
                numeric_cols.append(col)
                # Separate values the dictionary rules out on physical grounds
                # from the analysis sample. One impossible reading can move the
                # centre by an order of magnitude, which is precisely the failure
                # this topic warns about; the exclusion is stated, not silent.
                _lim = self._field_limits(col)
                _mask = self._out_of_range_mask(valid, _lim)
                n_oor = int(_mask.sum())
                analysis = valid[~_mask] if n_oor else valid
                summary[col] = {
                    "type": "numeric",
                    "n_total": int(total_rows),
                    "n_valid": int(len(analysis)),
                    "n_parseable": int(len(valid)),
                    "n_out_of_range": n_oor,
                    "n_missing": int(total_rows - len(valid)),
                    "n_unparseable": int(unparseable),
                    "missing_rate": float((total_rows - len(valid)) / total_rows) if total_rows else 0.0,
                    "range_violation_policy": ("excluded_from_centre_and_spread" if n_oor else "none"),
                    "mean": float(np.nanmean(analysis)) if len(analysis) else None,
                    "median": float(np.nanmedian(analysis)) if len(analysis) else None,
                    "std": float(np.std(analysis, ddof=1)) if len(analysis) > 1 else None,
                    "min": float(analysis.min()) if len(analysis) else None,
                    "max": float(analysis.max()) if len(analysis) else None,
                    **median_iqr(analysis.values),
                    "skewness": float(skewness(analysis.values)) if len(analysis) > 2 else None,
                    "kurtosis": float(kurtosis(analysis.values)) if len(analysis) > 3 else None,
                    "ci_95": mean_confidence_interval(analysis.values),
                }
            else:
                categorical_cols.append(col)
                raw = self.df[col].astype(str).str.strip()
                is_missing_mask = raw.str.lower().isin(MISSING_ENCODINGS)
                present = raw[~is_missing_mask]
                value_counts = present.value_counts()
                summary[col] = {
                    "type": "categorical",
                    "n_total": int(total_rows),
                    "n_valid": int(len(present)),
                    "n_missing": int(is_missing_mask.sum()),
                    "categories": {str(k): int(v) for k, v in value_counts.to_dict().items()},
                    "n_categories": int(len(value_counts)),
                }

        return {"summary": summary, "numeric_columns": numeric_cols,
                "categorical_columns": categorical_cols}

    def _field_limits(self, col: str):
        """Extract declared physical limits for a field from the dictionary.

        Accepts the several shapes a data dictionary may use: a
        `physical_limits` or `bounds` pair, or separate `min`/`max` keys. Values
        may be numbers or numeric strings; anything unusable is ignored rather
        than coerced, so a malformed dictionary degrades to IQR-only instead of
        silently inventing a range.
        """
        info = self._get_field_info(col) or {}

        def _num(v):
            if v is None:
                return None
            try:
                f = float(str(v).strip())
                return f if f == f and abs(f) != float("inf") else None
            except (TypeError, ValueError):
                return None

        pair = info.get("physical_limits") or info.get("bounds")
        lo = hi = None
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            lo, hi = _num(pair[0]), _num(pair[1])
        else:
            lo, hi = _num(info.get("min")), _num(info.get("max"))
        if lo is not None and hi is not None and lo > hi:
            lo, hi = None, None
        allow_zero = info.get("allow_zero")
        return {
            "lower": lo,
            "upper": hi,
            "allow_zero": allow_zero if isinstance(allow_zero, bool) else None,
            "declared": lo is not None or hi is not None,
        }

    @staticmethod
    def _out_of_range_mask(values, lim):
        """Boolean mask of values outside the declared physical range.

        Only a declared bound is used; with none the mask is all-False, so the
        distribution rule alone decides outlier status and nothing is dropped
        on a guess.
        """
        import numpy as _np
        arr = _np.asarray(values, dtype=float)
        mask = _np.zeros(arr.shape, dtype=bool)
        if lim.get("lower") is not None:
            mask |= (arr < float(lim["lower"]))
        if lim.get("upper") is not None:
            mask |= (arr > float(lim["upper"]))
        return mask

    @staticmethod
    def _sk_kurt_normal(values: np.ndarray) -> bool:
        """Skew/kurtosis heuristic used only when SciPy is unavailable.

        The moment test alone is blind to *balanced* mixtures: an equal-weight
        bimodal or trimodal sample has near-zero skew, and its excess kurtosis
        is bounded below by -2 for two modes / -1.5 for three, both of which sit
        inside the |kurtosis| <= 2 gate. A pooled response that mixes well
        separated groups would therefore be called normal purely because the
        modes cancel. A gap-based multimodality check closes that hole.
        """
        values = np.asarray(values, dtype=float)
        values = values[~np.isnan(values)]
        if len(values) < 8:
            sk = skewness(values)
            ku = kurtosis(values)
            if np.isnan(sk) or np.isnan(ku):
                return False
            return abs(sk) <= 1.0 and abs(ku) <= 2.0

        sk = skewness(values)
        ku = kurtosis(values)
        if np.isnan(sk) or np.isnan(ku):
            return False
        if abs(sk) > 1.0 or abs(ku) > 2.0:
            return False
        return not StatisticalAnalyzer._has_separated_modes(values)

    @staticmethod
    def _has_separated_modes(values: np.ndarray) -> bool:
        """Detect well-separated modes via large gaps in the sorted sample.

        Robust to the balanced-mixture blind spot above and deliberately
        conservative, using two independent conditions a real mode split must
        satisfy:

        * the gap must dwarf the typical neighbour spacing (a real hole in the
          support, not ordinary sampling jitter), AND
        * the gap must be a sizeable fraction of the sample's own spread. A
          genuine second mode sits far from the first, so the valley between
          them is comparable to the standard deviation. Without this floor, a
          strongly *rounded* sample (values stored to 2 dp, so neighbour gaps
          are tiny) can present a numerically "large" ratio while the absolute
          gap is a small fraction of a standard deviation — plain sampling
          sparsity, not a missing region between two clusters.
        """
        v = np.sort(np.asarray(values, dtype=float))
        n = len(v)
        if n < 8:
            return False
        diffs = np.diff(v)
        if not len(diffs):
            return False
        positive = diffs[diffs > 0]
        if len(positive) < 3:
            return False
        typical = float(np.median(positive))
        if typical <= 0:
            return False
        spread = float(np.std(v, ddof=1))
        if not np.isfinite(spread) or spread <= 0:
            return False
        gaps = np.where(diffs > max(8.0 * typical, 1e-12))[0]
        if not len(gaps):
            return False
        # A genuine mixture is balanced: the detector exists to catch equal-weight
        # bimodal/trimodal samples whose skew cancels. A gap that leaves one side
        # below a quarter of the sample is right-tail sparsity (a long skewed
        # tail), not a second mode, so it must not force a rank test. Requiring
        # the gap itself to reach a third of a standard deviation rules out the
        # quantisation false positive described above.
        min_side = max(3, int(0.25 * n))
        real = [g for g in gaps
                if (g + 1) >= min_side and (n - g - 1) >= min_side
                and diffs[g] >= 0.35 * spread]
        return len(real) >= 1

    def _detect_duplicates(self) -> Dict[str, Any]:
        """Group rows sharing the case's primary key and report the repeats.

        The key is the dictionary's `主键` / `primary_key` column, else the case
        contract's. With neither, an identifier-looking column is used only when
        it is nearly unique, so a genuine key is not confused with free text. If
        nothing qualifies the check returns `no_primary_key_declared` rather than
        inventing a key, because a fabricated key yields confident wrong
        deduplication.
        """
        fields = self.dictionary.get("fields", {}) or {}
        keys = [n for n, i in fields.items()
                if isinstance(i, dict) and i.get("primary_key") is True
                and n in self.df.columns]
        basis = "dictionary primary_key"

        if not keys:
            for k in (self._contract.get("primary_key") or []):
                if k in self.df.columns:
                    keys.append(k)
                    basis = "case contract primary_key"

        if not keys:
            n_rows = max(1, len(self.df))
            for c in self.df.columns:
                low = c.lower()
                if not any(t in low for t in ("_id", "id", "sample", "subject",
                                              "run", "key", "code")):
                    continue
                vals = self.df[c].astype(str).str.strip()
                present = vals[~vals.str.lower().isin(MISSING_ENCODINGS)]
                if len(present) and present.nunique() >= 0.5 * n_rows:
                    keys = [c]
                    basis = f"identifier-like column {c!r}"
                    break

        if not keys:
            return {"status": "no_primary_key_declared", "keys": [],
                    "groups": [], "group_count": 0, "duplicate_rows": 0,
                    "note": "No primary key declared; duplicates not assessed "
                            "rather than guessed."}

        norm = pd.DataFrame(
            {k: self.df[k].astype(str).str.strip().str.casefold() for k in keys})
        blank = norm.apply(
            lambda row: all(str(v).lower() in MISSING_ENCODINGS for v in row), axis=1)
        norm = norm[~blank]

        groups = []
        if len(norm):
            for keyval, frame in norm.groupby(list(norm.columns), sort=True):
                if len(frame) > 1:
                    key = list(keyval) if isinstance(keyval, tuple) else [keyval]
                    # +2: DataFrame index is 0-based and row 1 is the header.
                    rows = [int(i) + 2 for i in frame.index]
                    groups.append({"key": [str(x) for x in key],
                                   "rows": rows, "count": len(rows),
                                   "kept_row": rows[0],
                                   "repeat_rows": rows[1:]})
        dup_rows = sum(g["count"] - 1 for g in groups)
        return {
            "status": "ok", "keys": keys, "basis": basis,
            "group_count": len(groups), "duplicate_rows": dup_rows,
            "groups": groups,
            "note": ("Rows sharing the declared key are listed with their source "
                     "row numbers; the first is the retained copy and the rest "
                     "are flagged as repeats. Nothing is deleted silently."),
        }

    def _run_diagnostics(self, desc_stats: Dict[str, Any]) -> Dict[str, Any]:
        diagnostics = {"fields": {}, "summary": {}}
        numeric_cols = desc_stats["numeric_cols"] if "numeric_cols" in desc_stats else desc_stats["numeric_columns"]
        factors = {f["col"] for f in self._candidate_factors()} if len(self.df) else set()

        for col in numeric_cols:
            series = to_numeric(self.df[col])[0].dropna()
            if len(series) < 3:
                diagnostics["fields"][col] = {"status": "insufficient_data", "n": int(len(series))}
                continue

            data = series.values
            lim = self._field_limits(col)

            # Normality. For a column that will serve as the response in a
            # between-group test the relevant assumption is normality *within*
            # each group, not of the pooled sample: pooling three well-separated
            # groups produces a flat, non-normal mixture even when every group
            # is perfectly Gaussian. So when the column is numeric and at least
            # one factor exists, assess the worst within-group case and report
            # both the pooled and the per-group verdict.
            shapiro_stat, shapiro_p = np.nan, np.nan
            if SCIPY_AVAILABLE and 3 <= len(data) <= 5000:
                try:
                    shapiro_stat, shapiro_p = stats.shapiro(data)
                except Exception:
                    shapiro_stat, shapiro_p = np.nan, np.nan

            per_group = {}
            for f in (self._candidate_factors() if len(self.df) else []):
                if f["col"] == col:
                    continue
                frame = pd.DataFrame({
                    "_g": self.df[f["col"]].astype(str).str.strip(),
                    col: to_numeric(self.df[col])[0],
                })
                frame = frame[~frame["_g"].str.lower().isin(MISSING_ENCODINGS)
                              & frame[col].notna()]
                # Mirror the descriptive exclusion: a value the dictionary rules
                # out on physical grounds must not drive the within-group
                # normality verdict either, or one 9999 would paint its whole
                # group non-normal and force a non-parametric test.
                if lim.get("declared"):
                    frame = frame[~self._out_of_range_mask(frame[col].values, lim)]
                sizes = frame["_g"].value_counts()
                small = [(g, int(n)) for g, n in sizes.items() if n < 3]
                if small:
                    per_group[f["col"]] = {
                        "status": "skipped_small_groups",
                        "groups_below_3": dict(small),
                    }
                    continue
                verdicts = {}
                for g, sub in frame.groupby("_g"):
                    v = sub[col].values
                    if SCIPY_AVAILABLE and 3 <= len(v) <= 5000:
                        try:
                            _, pv = stats.shapiro(v)
                            verdicts[str(g)] = {"test": "shapiro", "p_value": float(pv),
                                                "is_normal": bool(pv > ALPHA)}
                            continue
                        except Exception:
                            pass
                    verdicts[str(g)] = {"test": "skew/kurtosis heuristic",
                                        "is_normal": bool(self._sk_kurt_normal(v))}
                per_group[f["col"]] = {"groups": verdicts}

            pooled_normal = None if np.isnan(shapiro_p) else bool(shapiro_p > ALPHA)
            if SCIPY_AVAILABLE:
                normality_evidence = "shapiro"
            else:
                normality_evidence = "skew/kurtosis heuristic (SciPy unavailable)"
                pooled_normal = bool(self._sk_kurt_normal(data))

            within_verdicts = []
            for fac, info in per_group.items():
                for g, v in (info.get("groups") or {}).items():
                    within_verdicts.append(bool(v.get("is_normal")))
            within_all_normal = bool(within_verdicts) and all(within_verdicts)

            # Outliers. Declared physical limits win over the distribution rule,
            # because an IQR outlier can be a legitimate high reading while a
            # value outside the plausible physical range cannot be.
            if lim["declared"]:
                mask = np.zeros(len(data), dtype=bool)
                if lim["lower"] is not None:
                    mask |= data < lim["lower"]
                if lim["upper"] is not None:
                    mask |= data > lim["upper"]
                outliers = data[mask]
                method = "physical_limits(dictionary)"
                lo_b, hi_b = lim["lower"], lim["upper"]
            else:
                q25, q75 = np.percentile(data, [25, 75])
                iqr = q75 - q25
                lo_b = q25 - 1.5 * iqr
                hi_b = q75 + 1.5 * iqr
                outliers = data[(data < lo_b) | (data > hi_b)]
                method = "IQR 1.5x (no dictionary limits)"

            zero_flag = None
            if lim["allow_zero"] is False and float(np.sum(data == 0)) > 0:
                zero_flag = int(np.sum(data == 0))

            diagnostics["fields"][col] = {
                "normality": {
                    "test": "shapiro" if SCIPY_AVAILABLE else "skipped",
                    "statistic": float(shapiro_stat) if not np.isnan(shapiro_stat) else None,
                    "p_value": float(shapiro_p) if not np.isnan(shapiro_p) else None,
                    "is_normal": pooled_normal,
                    "pooled_is_normal": pooled_normal,
                    "within_groups": per_group,
                    "within_all_normal": within_all_normal if within_verdicts else None,
                    "evidence": normality_evidence,
                },
                "outliers": {
                    "count": int(len(outliers)),
                    "outlier_rate": float(len(outliers) / len(data)),
                    "lower_bound": None if lo_b is None else float(lo_b),
                    "upper_bound": None if hi_b is None else float(hi_b),
                    "method": method,
                    "values": [float(v) for v in outliers[:20]],
                },
                "declared_limits": {
                    "lower": lim["lower"], "upper": lim["upper"],
                    "allow_zero": lim["allow_zero"],
                    "from_dictionary": lim["declared"],
                },
                "zero_not_allowed_count": zero_flag,
                "range": {"min": float(np.nanmin(data)), "max": float(np.nanmax(data))},
            }

        normal_fields = [c for c in numeric_cols
                         if diagnostics["fields"].get(c, {}).get("normality", {}).get("is_normal") is True]
        diagnostics["numeric_columns"] = numeric_cols
        diagnostics["categorical_columns"] = desc_stats.get("categorical_columns", [])
        diagnostics["summary"] = {
            "total_numeric_fields": len(numeric_cols),
            "fields_passing_normality": len(normal_fields),
            "fields_failing_normality": len(numeric_cols) - len(normal_fields),
            "total_outliers": sum(f.get("outliers", {}).get("count", 0) for f in diagnostics["fields"].values()),
            "outlier_method_counts": {},
        }
        for f in diagnostics["fields"].values():
            m = f.get("outliers", {}).get("method")
            if m:
                d = diagnostics["summary"]["outlier_method_counts"]
                d[m] = d.get(m, 0) + 1
        return diagnostics

    def _column_numeric_ratio(self, col: str) -> float:
        """Fraction of non-missing cells in `col` that parse as numbers."""
        vals = self.df[col].astype(str).str.strip()
        nonempty = vals[~vals.str.lower().isin(MISSING_ENCODINGS)]
        if len(nonempty) == 0:
            return 0.0
        parsed = pd.to_numeric(nonempty, errors="coerce")
        return float(parsed.notna().sum() / len(nonempty))

    def _candidate_factors(self) -> List[Dict[str, Any]]:
        """Enumerate every column that could legitimately act as a grouping factor.

        Returns a list ordered by table position. That order is the documented
        tie-break for which factor counts as the primary design factor: data
        dictionaries and cleaning work-orders list the design factor before
        covariates, and table order is deterministic and inspectable, unlike a
        score built from cardinality or balance.

        Admission rules, each tied to a concrete failure mode:

        * 2-10 levels, every level holding >=5 rows, and >=90% of cells present.
          Fewer than 5 rows per level makes any within-group variance estimate
          meaningless.
        * The column must not be numeric-coded. A fully numeric column of low
          cardinality is a measurement, a binned quantity or an ID, not a
          treatment factor.
        * No preference is given to fewer levels or to better balance. Ranking
          candidates that way once let a covariate (`Site`, 2 levels) displace
          the actual design factor (`Group`, 3 levels), so the pipeline reported
          a null site contrast as if it were the experiment's answer.
        """
        total = len(self.df)
        if total == 0:
            return []

        factors: List[Dict[str, Any]] = []
        for idx, c in enumerate(self.df.columns):
            raw = self.df[c].astype(str).str.strip()
            present = raw[~raw.str.lower().isin(MISSING_ENCODINGS)]
            if len(present) == 0 or len(present) / total < 0.9:
                continue
            levels = int(present.nunique())
            if not (2 <= levels <= 10):
                continue
            # A factor must not be a disguised numeric measurement — but a small
            # integer code (1/2/3 cultivars, 0/1 arms) is a label, not a quantity.
            # A declared categorical type decides first; otherwise the column must
            # be all-integer with few levels forming a compact code sequence.
            if self._column_numeric_ratio(c) >= 0.95 and not self._is_coded_categorical(c):
                continue
            counts = present.value_counts()
            if int(counts.min()) < 5:
                continue
            factors.append({
                "col": c,
                "order": idx,
                "n_levels": levels,
                "levels": sorted(counts.index.tolist()),
                "sizes": {str(k): int(v) for k, v in counts.to_dict().items()},
            })
        return factors

    def _declared_response(self, factor_cols):
        """Resolve the analysis response, preferring a stated contract.

        Priority, each step recorded in the audit trail:

        1. `response` in the case manifest;
        2. a dictionary field whose semantic marks it as the response
           (`响应变量`, `因变量`, `response`, `target`, `outcome`);
        3. the only numeric non-factor column, when exactly one exists;
        4. otherwise no response, reported as a limitation.

        Step 4 is deliberate. With several numeric predictors and no stated
        outcome, the honest output is a described limitation, not a p-value for
        whichever column happened to come first.
        """
        declared = self._contract.get("response") or getattr(
            self, "declared_response", None)
        if declared:
            if declared in self.df.columns:
                return declared, f"case contract names {declared!r}"
            return None, f"case contract names {declared!r}, absent from the table"

        for name, info in (self.dictionary.get("fields", {}) or {}).items():
            semantic = str((info or {}).get("semantic", "")).lower()
            if any(t in semantic for t in ("响应变量", "因变量", "响应值",
                                           "response", "target", "outcome")):
                if name in self.df.columns:
                    return name, f"dictionary semantic of {name!r}"

        numeric = []
        for c in self.df.columns:
            if c in factor_cols:
                continue
            num, _ = to_numeric(self.df[c])
            if int(num.notna().sum()) >= 10:
                numeric.append(c)
        if len(numeric) == 1:
            return numeric[0], f"sole numeric non-factor column {numeric[0]!r}"
        if not numeric:
            return None, "no numeric response column in the table"
        return None, ("several numeric candidates and the case names none: "
                      + ", ".join(repr(c) for c in numeric[:6]))

    def _is_coded_categorical(self, col: str) -> bool:
        """True when an all-numeric column is an integer code, not a measurement.

        Three conditions must hold together: every non-missing value is an
        integer, at most ten distinct levels, and the levels form a compact
        sequence. Real measurements fail this on real data (Iris sepal widths are
        not integers; Concrete Age spans 1..365), while a 1/2/3 cultivar field
        passes. A declared `类型` of categorical short-cuts the test.
        """
        info = self._get_field_info(col) or {}
        declared = str(info.get("type", "")).lower()
        if any(t in declared for t in ("分类", "类别", "categorical",
                                       "category", "label", "nominal", "factor")):
            return True

        vals = self.df[col].astype(str).str.strip()
        present = vals[~vals.str.lower().isin(MISSING_ENCODINGS)]
        if len(present) == 0:
            return False
        nums = pd.to_numeric(present, errors="coerce")
        if nums.isna().any():
            return False
        if not bool((nums == nums.round()).all()):
            return False
        levels = int(nums.nunique())
        if not (2 <= levels <= 10):
            return False
        lo, hi = float(nums.min()), float(nums.max())
        return (hi - lo) <= max(9.0, float(levels - 1))

    def _pick_grouping(self):
        """Return (primary_factor, response_column, factors) or None.

        The response is the first numeric column in table order that is not a
        candidate factor. Fixing one response keeps every contrast in the family
        comparable, so a single multiple-comparison correction is valid.
        """
        factors = self._candidate_factors()
        if not factors:
            return None
        primary = factors[0]
        factor_cols = {f["col"] for f in factors}

        response, basis = self._declared_response(factor_cols)
        self._response_basis = basis
        if response is None:
            return None

        # The case may also name the factor; a stated design outranks the
        # "first qualifying column" heuristic.
        wanted = self._contract.get("factor")
        if wanted and wanted != response:
            for f in factors:
                if f["col"] == wanted:
                    primary = f
                    break
        return primary, response, factors

    def _contrast(self, factor_col: str, value_col: str) -> Dict[str, Any]:
        """Compute one group contrast, with its own assumption evidence."""
        frame = pd.DataFrame({
            "_grp": self.df[factor_col].astype(str).str.strip(),
            value_col: to_numeric(self.df[value_col])[0],
        })
        frame = frame[~frame["_grp"].str.lower().isin(MISSING_ENCODINGS)
                      & frame[value_col].notna()]
        # Apply the dictionary's declared physical range here too. Descriptives
        # already drop impossible readings, but the group arrays that feed the
        # test were built from the raw column, so a single 9999 dragged the
        # group mean from ~13 to ~539 and flipped the test. The exclusion must
        # be consistent across every consumer of the response column.
        _lim = self._field_limits(value_col)
        if _lim.get("declared"):
            frame = frame[~self._out_of_range_mask(frame[value_col].values, _lim)]
        groups = sorted(frame["_grp"].unique().tolist())
        k = len(groups)
        arrays = [frame.loc[frame["_grp"] == g, value_col].values for g in groups]

        result: Dict[str, Any] = {
            "factor": factor_col,
            "response": value_col,
            "n_groups": k,
            "group_names": groups,
            "group_sizes": {g: int(len(a)) for g, a in zip(groups, arrays)},
            "n_total": int(frame.shape[0]),
        }
        if k < 2 or any(len(a) < 2 for a in arrays):
            result["status"] = "insufficient_groups"
            return result

        # Normality evidence: Shapiro-Wilk when SciPy is present, otherwise an
        # explicitly-labelled skew/kurtosis heuristic on the pooled response.
        desc = getattr(self, "_descr_cache", {})
        diag = getattr(self, "_diag_cache", {})
        field_normality = diag.get(value_col, {}).get("normality", {})
        normality_evidence = field_normality.get("evidence", "unknown")

        # Prefer the within-group verdict for this specific factor. ANOVA and
        # Kruskal-Wallis make a claim about the groups, so the pooled
        # distribution of a multi-modal response is the wrong yardstick.
        per_factor = (field_normality.get("within_groups") or {}).get(factor_col) or {}
        group_verdicts = per_factor.get("groups") or {}
        if group_verdicts:
            resp_normal = all(bool(v.get("is_normal")) for v in group_verdicts.values())
            normality_evidence = (
                ("%s, within-group per factor %s" % (normality_evidence, factor_col))
            )
        else:
            within_all = field_normality.get("within_all_normal")
            if within_all is not None:
                resp_normal = bool(within_all)
            elif field_normality.get("p_value") is not None:
                resp_normal = bool(field_normality.get("is_normal"))
            else:
                values = None
                frame = pd.DataFrame({
                    "_g": self.df[factor_col].astype(str).str.strip(),
                    value_col: to_numeric(self.df[value_col])[0],
                })
                pooled = frame[value_col].dropna().values
                if len(pooled) >= 4:
                    resp_normal = self._sk_kurt_normal(pooled)
                else:
                    resp_normal = False

        # Homogeneity of variance. For a *two-group* comparison the parametric
        # route is Welch's t-test, which does NOT assume equal variances: the
        # homogeneity check only chooses between the pooled (Student) and Welch
        # variants inside ttest_ind, so it must not gate whether a t-test is used
        # at all. Making it a hard gate was the bug: two perfectly Gaussian
        # groups with different spreads were forced onto Mann-Whitney even though
        # Welch is exactly the right test there. For k>=3 the only parametric
        # option implemented here is the pooled one-way ANOVA, which *does*
        # assume equal variances, so there homogeneity remains a hard gate. The
        # Levene form used is median-centred because it resists skew.
        eq_var, variance_evidence = self._equal_variance(arrays)

        if k == 2:
            if resp_normal:
                stat, pv, df, variant = ttest_ind(arrays[0], arrays[1])
                method = "independent_t_test"
            else:
                stat, pv, u1 = mannwhitneyu(arrays[0], arrays[1])
                method = "mannwhitney_u"
                df = None
                variant = ("variance_heterogeneous" if resp_normal
                           else "tie_corrected")
                result["u1"] = u1
        else:
            parametric_ok = bool(resp_normal and eq_var)
            if parametric_ok:
                stat, pv = _anova_f(arrays)
                method = "one_way_anova"
            else:
                stat, pv = _kruskal_h(arrays)
                method = "kruskal_wallis"
            df = k - 1
            variant = ("variance_heterogeneous" if resp_normal
                       else "tie_corrected")

        result.update({
            "status": "complete",
            "method": method,
            "statistic": None if stat is None or (isinstance(stat, float) and np.isnan(stat)) else float(stat),
            "p_value": None if pv is None or (isinstance(pv, float) and np.isnan(pv)) else float(pv),
            "df": df,
            "group_means": {g: float(np.nanmean(a)) for g, a in zip(groups, arrays)},
            "group_medians": {g: float(np.nanmedian(a)) for g, a in zip(groups, arrays)},
            "response_is_normal": resp_normal,
            "normality_evidence": normality_evidence,
            "variance_homogeneous": eq_var,
            "variance_evidence": variance_evidence,
            "variance_handling": variant,
            "arrays": arrays,
        })
        return result

    @staticmethod
    def _equal_variance(arrays):
        """Median-centred Levene test for equal within-group variances.

        Returns (is_homogeneous, evidence). When there are too few groups or
        degrees of freedom for the test to mean anything, homogeneity is assumed
        and the evidence string says so, rather than implying it was verified.
        """
        keep = [np.asarray(a, dtype=float) for a in arrays if len(a) >= 2]
        if len(keep) < 2:
            return True, "fewer than two groups; homogeneity not testable"
        devs = [np.abs(a - np.median(a)) for a in keep]
        k, n = len(devs), sum(len(d) for d in devs)
        if n - k < 2:
            return True, "insufficient df; homogeneity not testable"
        grand = float(np.concatenate(devs).mean())
        ss_b = sum(len(d) * (float(d.mean()) - grand) ** 2 for d in devs)
        ss_w = sum(float(((d - d.mean()) ** 2).sum()) for d in devs)
        if ss_w <= 0:
            return True, "zero spread of deviations; treated as homogeneous"
        f = (ss_b / (k - 1)) / (ss_w / (n - k))
        p = _f_sf(f, k - 1, n - k)
        if p is None or (isinstance(p, float) and np.isnan(p)):
            return True, "Levene p unavailable; assumed homogeneous"
        return bool(p >= ALPHA), (
            f"Brown-Forsythe Levene F({k - 1},{n - k})={f:.4g}, p={p:.4g}")

    @staticmethod
    def _holm(pvals: List[float], alpha: float = ALPHA) -> List[bool]:
        """Holm-Bonferroni step-down correction.

        Running one contrast per candidate factor is a family of tests. Holm
        controls the family-wise error rate at `alpha` without assuming
        independence, and is uniformly more powerful than plain Bonferroni at
        the same alpha, so it is the default for this family.
        """
        m = len(pvals)
        order = sorted(range(m), key=lambda i: (pvals[i] is None, pvals[i]))
        reject = [False] * m
        for rank, idx in enumerate(order):
            pv = pvals[idx]
            if pv is None:
                continue
            threshold = alpha / (m - rank)
            if pv <= threshold:
                reject[idx] = True
            else:
                break
        return reject

    def _run_inference(self, diagnostics: Dict[str, Any]) -> Dict[str, Any]:
        """Run the family of factor contrasts and pick a primary by table order."""
        self._diag_cache = diagnostics.get("fields", {})
        inference: Dict[str, Any] = {"method_selection": {}}

        picked = self._pick_grouping()
        if picked is None:
            inference["status"] = "no_grouping_variable"
            inference["method_selection"] = {
                "chosen_method": None,
                "reasoning": (
                    "No column qualifies as a grouping factor (needs 2-10 levels, "
                    ">=5 rows per level, >=90% present, not numeric-coded), or no "
                    "numeric response column with >=10 usable values exists. A "
                    "between-column t-test would not be interpretable, so none is run."
                ),
            }
            return inference

        primary, response, factors = picked
        contrasts = [self._contrast(f["col"], response) for f in factors]
        completed = [c for c in contrasts if c.get("status") == "complete"]

        # Multiple-comparison correction over the completed family.
        pvals = [c["p_value"] for c in completed]
        for c, rej in zip(completed, self._holm(pvals)):
            c["significant_raw"] = (c["p_value"] is not None and c["p_value"] < ALPHA)
            c["significant_holm"] = bool(rej)
            c["alpha_holm"] = ALPHA / len(completed) if completed else None

        prim = next((c for c in completed if c["factor"] == primary["col"]), None)

        inference["design"] = {
            "group_variable": primary["col"],
            "response_variable": response,
            "n_groups": primary["n_levels"],
            "group_names": primary["levels"],
            "group_sizes": primary["sizes"],
            "n_total": len(self.df),
            "selection_rule": (
                "primary factor = first qualifying factor in table order; "
                "all qualifying factors are reported as a Holm-corrected family"
            ),
            "candidate_factors": [f["col"] for f in factors],
        }

        if prim is None:
            inference["status"] = "primary_contrast_failed"
            inference["method_selection"] = {
                "chosen_method": None,
                "reasoning": "The primary factor did not yield a computable contrast.",
            }
            inference["family"] = [self._public_contrast(c) for c in contrasts]
            return inference

        inference["method_selection"] = {
            "response_basis": getattr(self, "_response_basis", "unrecorded"),
            "chosen_method": prim["method"],
            "response_is_normal": prim["response_is_normal"],
            "normality_evidence": prim["normality_evidence"],
            "variance_handling": prim["variance_handling"],
            "multiple_comparison": "holm",
            "family_size": len(completed),
            "reasoning": (
                "Response passes the normality check and the factor has %d levels "
                "-> parametric test" % prim["n_groups"]
                if prim["response_is_normal"] else
                "Response fails the normality check -> non-parametric test"
            ),
        }
        inference["test"] = {
            "type": prim["method"],
            "statistic": prim["statistic"],
            "p_value": prim["p_value"],
            "df": prim["df"],
            "group_means": prim["group_means"],
            "group_medians": prim["group_medians"],
        }
        inference["status"] = "complete"
        pv = prim["p_value"]
        inference["significance"] = {
            "alpha": ALPHA,
            "significant": bool(prim.get("significant_holm")),
            "significant_uncorrected": bool(prim.get("significant_raw")),
            "correction": "holm",
            "family_size": len(completed),
            "p_value": pv,
            "p_value_formatted": (
                f"p={pv:.4f}" if pv is not None and pv >= 0.001
                else ("p<0.001" if pv is not None else "N/A")
            ),
        }
        inference["family"] = [self._public_contrast(c) for c in contrasts]

        self._inference_cache = {
            "design": inference["design"],
            "arrays": prim["arrays"],
            "groups": prim["group_names"],
            "method": prim["method"],
            "u1": prim.get("u1"),
        }
        return inference

    @staticmethod
    def _public_contrast(c: Dict[str, Any]) -> Dict[str, Any]:
        """Strip numpy arrays and local diagnostics from a contrast record."""
        return {
            "factor": c.get("factor"),
            "n_groups": c.get("n_groups"),
            "group_sizes": c.get("group_sizes"),
            "method": c.get("method"),
            "statistic": c.get("statistic"),
            "p_value": c.get("p_value"),
            "df": c.get("df"),
            "group_means": c.get("group_means"),
            "group_medians": c.get("group_medians"),
            "significant_raw": c.get("significant_raw"),
            "significant_holm": c.get("significant_holm"),
            "status": c.get("status"),
        }

    def _compute_effect_sizes(self, inference: Dict[str, Any],
                               diagnostics: Dict[str, Any]) -> Dict[str, Any]:
        effect_sizes = {}
        cache = getattr(self, "_inference_cache", None)

        if cache and inference.get("test", {}).get("type"):
            arrays = cache["arrays"]
            groups = cache["groups"]
            method = inference["test"]["type"]

            if method == "independent_t_test":
                d = cohens_d(arrays[0], arrays[1])
                n1, n2 = len(arrays[0]), len(arrays[1])
                if n1 > 0 and n2 > 0 and not np.isnan(d):
                    # Hedges & Olkin (1985) approximation for the standard error
                    # of d, with the *t* critical value (not z): at n≈10 per
                    # group the normal quantile understates the interval.
                    se_d = math.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))
                    df_d = n1 + n2 - 2
                    t_crit = _t_critical(df_d, CONFIDENCE_LEVEL)
                    ci_lower, ci_upper = d - t_crit * se_d, d + t_crit * se_d
                else:
                    ci_lower, ci_upper = np.nan, np.nan
                effect_sizes["cohens_d"] = {
                    "value": float(d) if not np.isnan(d) else None,
                    "ci_lower": float(ci_lower) if not np.isnan(ci_lower) else None,
                    "ci_upper": float(ci_upper) if not np.isnan(ci_upper) else None,
                    "interpretation": self._interpret_cohens_d(d),
                    "thresholds": EFFECT_SIZE_THRESHOLDS["cohens_d"],
                }

            elif method == "mannwhitney_u":
                n1, n2 = len(arrays[0]), len(arrays[1])
                # rank-biserial r = 2*U1/(n1*n2) - 1 using the *directional* U1
                # carried through from the contrast computation. Using min(U1,U2)
                # would force every result to a positive sign and hide which
                # group scored higher.
                u1 = cache.get("u1")
                if u1 is not None and n1 > 0 and n2 > 0:
                    r = (2.0 * u1) / (n1 * n2) - 1.0
                else:
                    r = np.nan
                effect_sizes["rank_biserial_r"] = {
                    "value": float(r) if not np.isnan(r) else None,
                    "ci_lower": None, "ci_upper": None,
                    "interpretation": self._interpret_correlation(r),
                    "thresholds": EFFECT_SIZE_THRESHOLDS["r"],
                }

            else:
                k = len(arrays)
                n = sum(len(a) for a in arrays)
                stat = inference["test"]["statistic"]
                if stat is not None and k > 1 and n > k:
                    if method == "one_way_anova":
                        eta2 = (stat * (k - 1)) / (stat * (k - 1) + (n - k))
                        label = "eta_squared"
                    else:
                        # epsilon² = (H - k + 1) / (n - k). The previous version
                        # also clamped to [0,1] and used the same label mapping,
                        # which is right, but it compared k>1 twice and could
                        # yield NaN silently when H < k-1; clamp only at 0.
                        eta2 = (stat - k + 1) / (n - k)
                        label = "epsilon_squared"
                    eta2 = float(max(0.0, min(1.0, eta2 if not np.isnan(eta2) else 0.0)))
                    effect_sizes[label] = {
                        "value": eta2,
                        "ci_lower": None, "ci_upper": None,
                        "interpretation": self._interpret_eta2(eta2),
                        "thresholds": EFFECT_SIZE_THRESHOLDS[label],
                    }

        # Association between two categorical fields.
        #
        # This used to run on the first two categorical columns unconditionally,
        # which meant a table with a factor and a covariate reported the
        # factor-covariate association right next to the primary test. That number
        # is unrelated to the response and, when the covariate is nested in the
        # factor, it measures the design rather than a scientific finding. Only
        # report it when *neither* column is a candidate factor, and label it as
        # a separate descriptive association.
        factor_cols = {f["col"] for f in self._candidate_factors()} if len(self.df) else set()
        cat_cols = [c for c in self.df.columns
                    if c in diagnostics.get("categorical_columns", [])
                    and c not in factor_cols]
        if len(cat_cols) >= 2:
            crosstab = pd.crosstab(self.df[cat_cols[0]], self.df[cat_cols[1]])
            if crosstab.shape[0] > 1 and crosstab.shape[1] > 1:
                v = cramers_v(crosstab.values)
                effect_sizes["cramers_v"] = {
                    "value": float(v) if not np.isnan(v) else None,
                    "ci_lower": None, "ci_upper": None,
                    "between": [cat_cols[0], cat_cols[1]],
                    "role": "descriptive association between two non-factor fields",
                    "interpretation": self._interpret_cramers_v(v),
                    "thresholds": EFFECT_SIZE_THRESHOLDS["cramers_v"],
                }

        return effect_sizes

    def _fmt(self, v, spec=".3f", dash="N/A"):
        """Format a possibly-None / NaN statistic without raising."""
        if v is None:
            return dash
        try:
            if isinstance(v, float) and math.isnan(v):
                return dash
        except Exception:
            pass
        try:
            return format(v, spec)
        except (TypeError, ValueError):
            return dash

    def _generate_interpretation(self, inference: Dict[str, Any],
                                  effect_sizes: Dict[str, Any],
                                  diagnostics: Dict[str, Any]) -> str:
        L = []
        L.append(f"# 统计分析与结果解读 — {self.case_id}\n")
        L.append(f"**SciPy 可用**: {SCIPY_AVAILABLE}\n")
        L.append(f"**置信水平**: {CONFIDENCE_LEVEL:.0%}　**显著性水平 α**: {ALPHA}\n")
        L.append(f"**运行状态**: {self.results.get('status')}"
                 + (f"（{self.results.get('status_reason')}）"
                    if self.results.get("status_reason") else "") + "\n\n")

        # 1. Descriptive statistics
        L.append("## 一、描述统计\n")
        desc = self.results.get("descriptive_statistics", {})
        for col, st in desc.get("summary", {}).items():
            if st.get("type") == "numeric":
                ci = st.get("ci_95") or {}
                lo, hi = ci.get("ci_lower"), ci.get("ci_upper")
                ci_s = ""
                if lo is not None and hi is not None and not (isinstance(lo, float) and math.isnan(lo)):
                    ci_s = f", 95% CI [{lo:.2f}, {hi:.2f}]"
                L.append(
                    f"- **{col}**: n={st['n_valid']}, 缺失 {st['n_missing']} "
                    f"({st['missing_rate']:.1%}), 均值={self._fmt(st['mean'])} "
                    f"(SD={self._fmt(st['std'])}), 中位数={self._fmt(st['median'])} "
                    f"[IQR {self._fmt(st['q25'])}–{self._fmt(st['q75'])}], "
                    f"偏度={self._fmt(st['skewness'])}, 峰度={self._fmt(st['kurtosis'])}{ci_s}\n"
                )
            else:
                L.append(
                    f"- **{col}**（分类）: {st['n_valid']} 个有效值, "
                    f"{st['n_categories']} 个类别, 缺失 {st['n_missing']}\n"
                )

        # 2. Assumption diagnostics
        L.append("\n## 二、统计假设诊断\n")
        diag = self.results.get("assumption_diagnostics", {})
        for col, fd in diag.get("fields", {}).items():
            if "normality" not in fd:
                continue
            nm = fd["normality"]
            p = nm.get("p_value")
            if p is None:
                verdict = "未执行（缺少 SciPy，改用偏度/峰度启发式）"
                p_s = "p=N/A"
            else:
                verdict = "通过" if nm.get("is_normal") else "未通过"
                p_s = f"p={p:.4g}"
            out = fd.get("outliers", {})
            L.append(
                f"- **{col}**: 正态性 {nm['test']} {p_s}（{verdict}）；"
                f"离群点 {out.get('count', 0)} 个 ({out.get('outlier_rate', 0):.2%})，"
                f"判据 {out.get('method', 'IQR 1.5x')}\n"
            )
        summ = diag.get("summary", {})
        L.append(
            f"- 小结：{summ.get('total_numeric_fields', 0)} 个数值字段，"
            f"{summ.get('fields_passing_normality', 0)} 个通过正态性，"
            f"共检出 {summ.get('total_outliers', 0)} 个离群点\n"
        )

        # 3. Inference
        L.append("\n## 三、推断统计\n")
        inf = self.results.get("inferential_statistics", {})
        design = inf.get("design")
        if design:
            gs = ", ".join(f"{g}(n={n})" for g, n in design["group_sizes"].items())
            L.append(f"- **设计**: 分组变量 `{design['group_variable']}`（{design['n_groups']} 组）"
                     f"→ 响应变量 `{design['response_variable']}`\n")
            L.append(f"- **各组样本量**: {gs}\n")
        ms = inf.get("method_selection", {})
        if ms.get("chosen_method"):
            L.append(f"- **方法选择**: {ms['chosen_method']}（依据：{ms.get('reasoning', '')}；"
                     f"正态性证据：{ms.get('normality_evidence', 'n/a')}）\n")
        if "test" in inf and inf["test"].get("p_value") is not None:
            t = inf["test"]
            stat_s = self._fmt(t.get("statistic"), ".4f")
            L.append(f"- **检验统计量**: {t['type']} = {stat_s}"
                     + (f"（df={self._fmt(t.get('df'), '.2f')}）" if t.get("df") is not None else "") + "\n")
            L.append(f"- **p 值**: {inf['significance']['p_value_formatted']}\n")
            if t.get("group_means"):
                L.append("- 各组均值: " + ", ".join(
                    f"{g}={self._fmt(v)}" for g, v in t["group_means"].items()) + "\n")
            if t.get("group_medians"):
                L.append("- 各组中位数: " + ", ".join(
                    f"{g}={self._fmt(v)}" for g, v in t["group_medians"].items()) + "\n")
            sig = inf["significance"]
            if sig.get("significant"):
                L.append(f"- **结论**: 在 α={ALPHA} 下（Holm 校正，检验族 {sig.get('family_size')} 项），"
                         f"组间差异具有统计学显著性\n")
            elif sig.get("significant_uncorrected"):
                L.append(f"- **结论**: 未校正 p<{ALPHA}，但经 Holm 校正（检验族 "
                         f"{sig.get('family_size')} 项）后不再显著；不宜作为独立结论\n")
            else:
                L.append(f"- **结论**: 在 α={ALPHA} 下，未发现组间差异达到统计学显著性\n")

            fam = inf.get("family") or []
            if len(fam) > 1:
                L.append(f"\n**同族其它对比**（响应变量同为 `{inf['design']['response_variable']}`，"
                         f"按 Holm 校正判定）：\n")
                for c in fam:
                    mark = "显著" if c.get("significant_holm") else "不显著"
                    L.append(
                        f"  - `{c['factor']}`（{c['n_groups']} 组）："
                        f"{c.get('method')} p={self._fmt(c.get('p_value'), '.4g')} → {mark}\n")
        elif inf.get("status") == "no_grouping_variable":
            L.append(f"- **未执行组间检验**: {ms.get('reasoning', '')}\n")
        else:
            L.append("- **未执行组间检验**: 数据不足以定义有意义的比较设计\n")

        # 4. Effect sizes
        L.append("\n## 四、效应量与不确定性\n")
        any_es = False
        for name, es in effect_sizes.items():
            val = es.get("value")
            if val is None:
                continue
            any_es = True
            ci = ""
            if es.get("ci_lower") is not None and es.get("ci_upper") is not None:
                ci = f"，95% CI [{es['ci_lower']:.3f}, {es['ci_upper']:.3f}]"
            L.append(f"- **{name}** = {val:.4f}{ci} — {es.get('interpretation', '')}\n")
        if not any_es:
            L.append("- 无可用效应量（无有效分组比较或关联分析）\n")

        # 5. Interpretation
        L.append("\n## 五、结果解读\n")
        sig = inf.get("significance", {}).get("significant")
        if design and sig:
            L.append("1. **统计学显著不等于实际重要**：效应量及其置信区间决定结论能走多远。\n")
            L.append("2. **置信区间**：区间若包含 0（或 1，对比例类指标），说明效应方向仍不确定。\n")
            L.append("3. **多重比较**：若同时检验多个响应变量，需按 Holm/BH 校正后重新判定显著性。\n")
            L.append("4. **因果限制**：本结果为观察性组间关联，不构成因果证据。\n")
        elif design and sig is False:
            L.append("1. **未发现显著差异**：不拒绝零假设，但不等于证明无差异。\n")
            L.append("2. **可能原因**：效应量小、样本量不足、组内方差过大、分组变量选错。\n")
            L.append("3. **建议**：报告效应量与置信区间，用区间宽度量化结论的可信度。\n")
        else:
            L.append("1. 本次未执行组间推断检验，仅提供描述统计与假设诊断。\n")
            L.append("2. 如需推断结论，请提供带明确分组或处理标识的数据。\n")

        # 6. Uncertainty
        L.append("\n## 六、不确定性与局限\n")
        for u in self.results.get("uncertainties", []):
            L.append(f"- {u}\n")
        L.append("- 本报告所有数字均由输入数据实测计算，未作模拟、插补或外推。\n")
        L.append(f"- 正态性检验{'依赖 SciPy' if SCIPY_AVAILABLE else '因缺少 SciPy 而以偏度/峰度启发式替代'}，"
                 f"小样本结论需谨慎。\n")
        return "".join(L)

    def _interpret_eta2(self, v: float) -> str:
        if v is None or np.isnan(v):
            return "无法计算"
        th = EFFECT_SIZE_THRESHOLDS["eta_sq"]
        if v < th["small"]:
            return "解释力极小，实际意义有限"
        elif v < th["medium"]:
            return "小解释力"
        elif v < th["large"]:
            return "中等解释力，具有实际意义"
        else:
            return "大解释力，组别解释了大部分变异"

    def _interpret_cohens_d(self, d: float) -> str:
        if np.isnan(d):
            return "无法计算"
        abs_d = abs(d)
        if abs_d < EFFECT_SIZE_THRESHOLDS["cohens_d"]["small"]:
            return "效应量极小，实际意义有限"
        elif abs_d < EFFECT_SIZE_THRESHOLDS["cohens_d"]["medium"]:
            return "小效应，可能具有实际意义"
        elif abs_d < EFFECT_SIZE_THRESHOLDS["cohens_d"]["large"]:
            return "中等效应，具有实际意义"
        else:
            return "大效应，具有明确的实际意义"

    def _interpret_correlation(self, r: float) -> str:
        if np.isnan(r):
            return "无法计算"
        return self._interpret_correlation_generic(abs(r))

    def _interpret_cramers_v(self, v: float) -> str:
        if np.isnan(v):
            return "无法计算"
        return self._interpret_correlation_generic(abs(v))

    def _interpret_correlation_generic(self, abs_val: float) -> str:
        if abs_val < 0.1:
            return "关联极弱，实际意义有限"
        elif abs_val < 0.3:
            return "弱关联"
        elif abs_val < 0.5:
            return "中等关联"
        else:
            return "强关联"

    def _compile_uncertainties(self, diagnostics: Dict, inference: Dict) -> List[str]:
        uncertainties = []
        for col, fdiag in diagnostics.get("fields", {}).items():
            if fdiag.get("normality", {}).get("is_normal") is False:
                uncertainties.append(f"字段 {col} 不满足正态性假设，推断结果需谨慎解读")
            if fdiag.get("outliers", {}).get("outlier_rate", 0) > 0.05:
                uncertainties.append(
                    f"字段 {col} 存在 {fdiag['outliers']['outlier_rate']:.1%} 的离群点，"
                    f"可能影响均值和方差（IQR 判据只作提示，不代表这些值一定错误）")
        sig = inference.get("significance", {}).get("significant")
        if sig is True:
            uncertainties.append("结果统计显著，但实际意义取决于效应量大小与置信区间宽度")
        if inference.get("status") == "no_grouping_variable":
            uncertainties.append("未找到合适的低基数分组变量，本次未做组间推断检验")
        if not uncertainties:
            uncertainties.append("未发现明显不确定性；所有推断基于实际数据计算")
        return uncertainties

    def _write_outputs(self, interpretation: str):
        result_path = os.path.join(self.out_dir, "result.json")
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2, default=str)

        # diagnostics/<case>_assumptions.json
        diag_path = os.path.join(self.out_dir, "diagnostics", f"{self.case_id}_assumptions.json")
        diag_payload = {
            "case_id": self.case_id,
            "scipy_available": SCIPY_AVAILABLE,
            "alpha": ALPHA,
            "fields": self.results.get("assumption_diagnostics", {}).get("fields", {}),
            "summary": self.results.get("assumption_diagnostics", {}).get("summary", {}),
            "method_selection": self.results.get("inferential_statistics", {}).get("method_selection", {}),
        }
        with open(diag_path, "w", encoding="utf-8") as f:
            json.dump(diag_payload, f, ensure_ascii=False, indent=2, default=str)

        audit_path = os.path.join(self.out_dir, "audit", f"{self.case_id}_audit.jsonl")
        with open(audit_path, "w", encoding="utf-8") as f:
            for entry in self.audit_log:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        interp_path = os.path.join(self.out_dir, "interpretation", f"{self.case_id}_interpretation.md")
        with open(interp_path, "w", encoding="utf-8") as f:
            f.write(interpretation)

        report_path = os.path.join(self.out_dir, "report.md")
        self._write_report(report_path)

    def _write_report(self, path: str):
        lines = []
        lines.append(f"# 统计分析完整报告 — {self.case_id}\n\n")
        lines.append(f"**数据文件**: {os.path.basename(self.data_path)}  ")
        lines.append(f"**数据字典**: {os.path.basename(self.dict_path)}  \n")
        lines.append(f"**运行时间**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n\n")

        lines.append("## 输入校验\n")
        lines.append(f"- 行数: {len(self.df)}\n")
        lines.append(f"- 列数: {len(self.df.columns)}\n")
        lines.append(f"- 列名: {', '.join(self.df.columns)}\n\n")

        lines.append("## 描述统计\n\n")
        for col, s in self.results.get("descriptive_statistics", {}).get("summary", {}).items():
            if s.get("type") == "numeric":
                lines.append(
                    f"| {col} | n={s['n_valid']} | 均值={self._fmt(s['mean'], '.2f')} "
                    f"| 中位数={self._fmt(s['median'], '.2f')} | SD={self._fmt(s['std'], '.2f')} |\n")
        lines.append("\n## 假设诊断\n\n")
        for col, fdiag in self.results.get("assumption_diagnostics", {}).get("fields", {}).items():
            if "normality" not in fdiag:
                continue
            p = fdiag["normality"].get("p_value")
            p_str = self._fmt(p, ".4f") if p is not None else "未执行"
            out = fdiag.get("outliers", {})
            lines.append(f"- {col}: 正态性 p={p_str}, 离群点={out.get('count', 0)}\n")
        lines.append("\n## 推断结果\n\n")
        inf = self.results.get("inferential_statistics", {})
        if "test" in inf and inf["test"].get("p_value") is not None:
            lines.append(f"- 方法: {inf['test']['type']}\n")
            lines.append(f"- 检验统计量: {self._fmt(inf['test'].get('statistic'), '.4f')}\n")
            lines.append(f"- p 值: {inf['significance']['p_value_formatted']}\n")
            lines.append(f"- 显著: {inf['significance']['significant']}\n")
        else:
            lines.append(f"- 未执行组间检验: {inf.get('status')}\n")
        lines.append("\n## 效应量\n\n")
        for name, es in self.results.get("effect_sizes", {}).items():
            lines.append(f"- {name}: {self._fmt(es.get('value'), '.4f')} — {es.get('interpretation', '')}\n")
        lines.append("\n## 审计轨迹\n\n")
        lines.append(f"- 步骤数: {len(self.audit_log)}\n")
        lines.append(f"- 详见 `audit/{self.case_id}_audit.jsonl`\n")
        lines.append("\n---\n*报告由 Statistical Analysis Skill 自动生成；所有数字均来自实际输入数据*\n")

        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(lines))


# ── CLI ────────────────────────────────────────────────────────────────────

def _load_case_manifest(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    if not isinstance(manifest, dict):
        raise ValueError("case.json is not a JSON object")
    return manifest


def _first_text(mapping: Any, keys: Tuple[str, ...]) -> Optional[str]:
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _resolve_manifest_path(value: Optional[str], case_path: Optional[str]) -> Optional[str]:
    if not value:
        return None
    if os.path.isabs(value) or not case_path:
        return value
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(case_path)), value))


def main():
    parser = argparse.ArgumentParser(description="Statistical Analysis & Result Interpretation Skill")
    parser.add_argument("--input", required=False,
                        help="Path to data table (optional when --case supplies it)")
    parser.add_argument("--dictionary", required=False,
                        help="Path to data dictionary (optional when --case supplies it)")
    parser.add_argument("--config", default=None,
                        help="Path to rule config (default: config.yaml beside this script)")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--case-id", default=None,
                        help="Case identifier (default: case.json's case_id, else 'case')")
    parser.add_argument("--contract", default=None,
                        help="Path to case.json supplied with the case")
    parser.add_argument("--case", default=None,
                        help="Path to the platform's /input/case.json; derives input, "
                             "dictionary, case_id and the output contract when not given")
    parser.add_argument("--db-table", default=None,
                        help="SQLite table to read (default: the largest)")
    args = parser.parse_args()

    case_path = os.path.abspath(args.case) if args.case else None
    manifest: Dict[str, Any] = {}
    if case_path:
        try:
            manifest = _load_case_manifest(case_path)
        except Exception as e:
            print(f"[ERROR] cannot read case manifest: {e}")
            return 2
    dataset = manifest.get("dataset") if isinstance(manifest.get("dataset"), dict) else {}

    data_value = (args.input
                  or _first_text(manifest, ("data", "data_file", "input", "table",
                                            "table_file"))
                  or _first_text(dataset, ("data", "file", "path", "table")))
    dict_value = (args.dictionary
                  or _first_text(manifest, ("dictionary", "dict", "data_dictionary",
                                            "dictionary_file"))
                  or _first_text(dataset, ("dictionary", "dict")))
    if not data_value:
        parser.error("--input is required unless --case names the data file")
    if not dict_value:
        parser.error("--dictionary is required unless --case names the dictionary")

    data_path = _resolve_manifest_path(data_value, case_path)
    dict_path = _resolve_manifest_path(dict_value, case_path)
    case_id = args.case_id or manifest.get("case_id") or "case"
    config_path = args.config
    if not config_path:
        config_value = _first_text(manifest, ("config", "config_file"))
        config_path = (_resolve_manifest_path(config_value, case_path) if config_value
                       else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "config.yaml"))
    contract_path = args.contract or case_path

    analyzer = StatisticalAnalyzer(data_path, dict_path, config_path, args.out, case_id)
    # The constructor has already run, so the path must be set and the manifest
    # re-read here; merely assigning it would leave self._contract empty and
    # silently disable every contract-driven rule.
    analyzer.contract_path = contract_path
    analyzer.db_table = args.db_table
    if contract_path:
        analyzer._contract_loader()
    try:
        results = analyzer.analyze()
        print(f"[OK] {case_id}: Analysis complete")
        print(f"  → result.json: {os.path.join(args.out, 'result.json')}")
        print(f"  → interpretation: {os.path.join(args.out, 'interpretation', case_id + '_interpretation.md')}")
        print(f"  → audit: {os.path.join(args.out, 'audit', case_id + '_audit.jsonl')}")
        return 0
    except Exception as e:
        print(f"[ERROR] Analysis failed: {e}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
