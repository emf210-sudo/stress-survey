"""Scoring and statistical analysis for the Rutgers Student Stress Study.

Kept separate from the Streamlit UI so every calculation can be tested and
explained on its own in the project report.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# --------------------------------------------------------------------------
# Study design constants
# --------------------------------------------------------------------------
SCHOOLS = [
    "School of Engineering (SOE)",
    "Rutgers Business School (RBS)",
    "Ernest Mario School of Pharmacy (EMSOP)",
    "School of Communication and Information (SCI)",
    "School of Arts and Sciences (SAS)",
]

# Predictor ("factor") columns -> readable labels
FACTORS = {
    "sleep_hours": "Sleep (hrs/night)",
    "study_hours": "Study time (hrs/week)",
    "work_hours": "Paid work (hrs/week)",
    "exercise_hours": "Exercise (hrs/week)",
    "financial_worry": "Financial worry (1-5)",
    "personal_pressure": "Personal/relationship pressure (1-5)",
}

HEADERS = [
    "timestamp", "school",
    "sleep_hours", "study_hours", "work_hours", "exercise_hours",
    "overwhelmed", "anxious", "overall_stress",
    "financial_worry", "personal_pressure",
    "stress_score", "classification",
]

NUMERIC_COLS = [h for h in HEADERS if h not in ("timestamp", "school", "classification")]

# Classification rule: Under Stress if stress_score >= CUTOFF (scale 0-100)
CUTOFF = 50.0
ALPHA = 0.05


# --------------------------------------------------------------------------
# Stress score + classification
# --------------------------------------------------------------------------
def compute_score(overwhelmed: int, anxious: int, overall: int) -> float:
    """Stress score on a 0-100 scale.

    Each of the three stress-symptom items is rescaled to 0-1
    (Likert 1-5 items: (x-1)/4; overall 1-10 item: (x-1)/9), the three are
    averaged, and the average is multiplied by 100.
    """
    parts = [(overwhelmed - 1) / 4, (anxious - 1) / 4, (overall - 1) / 9]
    return round(100 * sum(parts) / 3, 1)


def classify(score: float) -> str:
    return "Under Stress" if score >= CUTOFF else "Stress-Free"


# --------------------------------------------------------------------------
# Descriptive / estimation
# --------------------------------------------------------------------------
def mean_ci(x, conf=0.95):
    """Point estimate and t-based confidence interval for a mean."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, np.nan, np.nan
    lo, hi = stats.t.interval(conf, n - 1, loc=m, scale=stats.sem(x))
    return m, float(lo), float(hi)


def school_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for school, g in df.groupby("school"):
        m, lo, hi = mean_ci(g["stress_score"])
        rows.append({
            "School": school,
            "n": len(g),
            "Mean score": round(m, 2),
            "SD": round(g["stress_score"].std(), 2),
            "95% CI low": round(lo, 2),
            "95% CI high": round(hi, 2),
            "% Under Stress": round(100 * (g["classification"] == "Under Stress").mean(), 1),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Differences between schools (one-way ANOVA + checks)
# --------------------------------------------------------------------------
def anova_block(df: pd.DataFrame):
    """One-way ANOVA of stress_score by school, plus assumption checks.

    Returns None if there are fewer than two schools with at least 2 responses.
    """
    groups = {s: g["stress_score"].values for s, g in df.groupby("school") if len(g) >= 2}
    if len(groups) < 2:
        return None
    arrays = list(groups.values())
    f_stat, p_val = stats.f_oneway(*arrays)

    allv = np.concatenate(arrays)
    grand = allv.mean()
    ss_between = sum(len(a) * (a.mean() - grand) ** 2 for a in arrays)
    ss_total = ((allv - grand) ** 2).sum()
    eta_sq = ss_between / ss_total if ss_total > 0 else np.nan

    lev_stat, lev_p = stats.levene(*arrays)
    kw_stat, kw_p = stats.kruskal(*arrays)

    # Normality of residuals (value minus its own group mean)
    resid = np.concatenate([a - a.mean() for a in arrays])
    sw_p = stats.shapiro(resid)[1] if 3 <= len(resid) <= 5000 else np.nan

    return {
        "k": len(groups), "N": len(allv),
        "df_between": len(groups) - 1, "df_within": len(allv) - len(groups),
        "F": f_stat, "p": p_val, "eta_sq": eta_sq,
        "levene_p": lev_p, "kruskal_H": kw_stat, "kruskal_p": kw_p, "shapiro_p": sw_p,
    }


def tukey_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.groupby("school")["stress_score"].transform("size") >= 2]
    res = pairwise_tukeyhsd(d["stress_score"], d["school"], alpha=ALPHA)
    data = res.summary().data
    return pd.DataFrame(data[1:], columns=data[0])


# --------------------------------------------------------------------------
# Regression: which factors drive stress?
# --------------------------------------------------------------------------
def _usable_predictors(d: pd.DataFrame):
    return [c for c in FACTORS if d[c].nunique() > 1]


def raw_regression(df: pd.DataFrame):
    """OLS of stress_score on all factors (original units)."""
    preds = _usable_predictors(df)
    if not preds or len(df) < len(preds) + 5:
        return None, preds
    model = smf.ols("stress_score ~ " + " + ".join(preds), df).fit()
    return model, preds


def regression_table(model) -> pd.DataFrame:
    ci = model.conf_int()
    out = pd.DataFrame({
        "Coefficient": model.params,
        "Std. error": model.bse,
        "t": model.tvalues,
        "p-value": model.pvalues,
        "95% CI low": ci[0],
        "95% CI high": ci[1],
    })
    out.index = [FACTORS.get(i, "Intercept" if i == "Intercept" else i) for i in out.index]
    return out.round(4)


def standardized_fit(d: pd.DataFrame):
    """OLS on z-scored variables so coefficients are comparable (std. betas)."""
    cols = ["stress_score"] + list(FACTORS)
    z = (d[cols] - d[cols].mean()) / d[cols].std(ddof=0)
    z = z.dropna(axis=1)
    preds = [c for c in FACTORS if c in z.columns]
    if "stress_score" not in z.columns or not preds or len(z) < len(preds) + 3:
        return None, []
    return smf.ols("stress_score ~ " + " + ".join(preds), z).fit(), preds


def std_betas(df: pd.DataFrame) -> pd.Series:
    model, preds = standardized_fit(df)
    if model is None:
        return pd.Series(dtype=float)
    s = model.params.drop("Intercept")
    s.index = [FACTORS[i] for i in s.index]
    return s


def betas_by_school(df: pd.DataFrame, min_n: int = 15) -> pd.DataFrame:
    """Standardized betas fitted separately within each school."""
    cols = {}
    for school, g in df.groupby("school"):
        if len(g) >= min_n:
            b = std_betas(g)
            if not b.empty:
                cols[school] = b
    return pd.DataFrame(cols).reindex([FACTORS[k] for k in FACTORS])


def interaction_test(df: pd.DataFrame):
    """F-test: do factor effects differ by school?

    Compares  stress ~ factors + school   (reduced)
    with      stress ~ factors * school   (full).
    Returns dict or None if it cannot be fitted.
    """
    preds = _usable_predictors(df)
    if df["school"].nunique() < 2 or not preds:
        return None
    base = " + ".join(preds)
    try:
        reduced = smf.ols(f"stress_score ~ {base} + C(school)", df).fit()
        full = smf.ols(f"stress_score ~ ({base}) * C(school)", df).fit()
        if full.df_resid < 10:
            return None
        tbl = anova_lm(reduced, full)
        row = tbl.iloc[1]
        if np.isnan(row["F"]):
            return None
        return {"F": float(row["F"]), "p": float(row["Pr(>F)"]),
                "df_num": int(row["df_diff"]), "df_den": int(full.df_resid)}
    except Exception:
        return None
