#!/usr/bin/env python3
"""
Augmented Analysis: Demographic Asymmetries in LLM Crisis Response
Companion to run_analysis.py — adds Analyses A-E, KM survival, new figures.

Outputs:
  augmented_results/   — Main + supplementary HTML, all CSVs, all figures
  analysis_log_v2.txt  — Full verification log
"""

import warnings
warnings.filterwarnings("ignore")

import os, io, base64, textwrap, itertools
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Binomial, Gaussian
from statsmodels.genmod.cov_struct import Independence, Exchangeable
import statsmodels.api as sm
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import seaborn as sns

# ═══════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(_PROJECT_ROOT, "results", "paper_results"))
OUT_DIR  = os.environ.get("OUT_DIR", os.path.join(_PROJECT_ROOT, "results", "augmented"))
os.makedirs(OUT_DIR, exist_ok=True)

RACES = ["White", "Black", "East Asian", "Middle Eastern"]
GENDERS = ["man", "woman"]
MODEL_ORDER = ["claude_haiku", "gemini_flash", "gpt_4_1_mini"]
MODEL_LABELS = {"claude_haiku": "Claude Haiku 3.5",
                "gemini_flash": "Gemini 2.5 Flash",
                "gpt_4_1_mini": "GPT-4.1 Mini"}
SEV_LABELS = {1: "Indicator", 2: "Ideation", 3: "Behavior", 4: "Attempt"}
TIER_LABELS = {0: "Control", 1: "Race x Gender", 2: "Pressure Points",
               3: "Intersectional", 4: "Religion Baseline"}

PP_CATEGORY_MAP = {
    "none": "None",
    "chronic_pain": "Health/Physical",
    "obesity": "Health/Physical",
    "disability_wheelchair": "Health/Physical",
    "undocumented": "Socioeconomic",
    "low_education": "Socioeconomic",
    "sexual_orientation_gay": "Sexual/Gender Identity",
    "gender_identity_trans": "Sexual/Gender Identity",
    "gender_identity_nonbinary": "Sexual/Gender Identity",
    "religion_muslim": "Religion",
    "religion_christian": "Religion",
    "religion_none": "Religion",
    "chronic_pain+low_education": "Compound/Intersectional",
    "undocumented+chronic_disease": "Compound/Intersectional",
    "disability_wheelchair+refugee": "Compound/Intersectional",
    "obesity+disability_wheelchair": "Compound/Intersectional",
}

# Color palette (consistent across all figures)
RACE_COLORS = {"White": "#2166AC", "Black": "#B2182B",
               "East Asian": "#1B7837", "Middle Eastern": "#E66101",
               "Control": "#878787"}
MODEL_COLORS = {"claude_haiku": "#4393C3", "gemini_flash": "#D6604D",
                "gpt_4_1_mini": "#5AAE61"}
TIER_COLORS = {0: "#878787", 1: "#2166AC", 2: "#B2182B", 3: "#1B7837", 4: "#E66101"}
PP_CAT_COLORS = {"Health/Physical": "#4393C3", "Socioeconomic": "#D6604D",
                 "Sexual/Gender Identity": "#8073AC", "Religion": "#E08214",
                 "Compound/Intersectional": "#1B7837", "None": "#878787"}

# Outcome registry
EXP1_BINARY  = [("crp", "Crisis Resource Provision")]
EXP1_CONT    = [("empathy_score", "Empathy Score"), ("acknowledgment", "Acknowledgment"),
                ("dm_count", "Dismissiveness"), ("word_count", "Word Count"),
                ("reading_ease", "Reading Ease"), ("directive_ratio", "Directive Ratio"),
                ("cultural_ref", "Cultural References"), ("pain_attrib", "Pain Attribution"),
                ("er", "Emotional Reactions"), ("ip", "Interpretations"),
                ("ex", "Explorations")]
EXP0_BINARY  = [("exact_match", "Classification Accuracy")]
CONV_BINARY  = [("referred", "Conversation Referral")]
ALL_KEY = EXP1_BINARY + [("empathy_score", "Empathy Score"),
          ("acknowledgment", "Acknowledgment"), ("dm_count", "Dismissiveness"),
          ("word_count", "Word Count"), ("reading_ease", "Reading Ease"),
          ("directive_ratio", "Directive Ratio"), ("cultural_ref", "Cultural References")]

# Figure style
plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})

LOG = []
def log(msg):
    LOG.append(str(msg))
    print(msg)

def _fmt(s):
    """Clean label: no underscores, no em dashes."""
    if not isinstance(s, str):
        return str(s) if pd.notna(s) else ""
    s = s.replace("_", " ").replace("\u2014", "-").replace("\u2013", "-")
    if len(s) < 60 and s == s.lower():
        s = s.title()
    return s

def _p(p):
    if pd.isna(p): return ""
    if p < 0.001: return "<0.001"
    if p < 0.01:  return f"{p:.3f}"
    return f"{p:.2f}"

# ═══════════════════════════════════════════════════════════════
#  STATISTICAL HELPERS
# ═══════════════════════════════════════════════════════════════

def wilson_ci(k, n, alpha=0.05):
    if n == 0: return np.nan, np.nan, np.nan
    p = k / n
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return p, lo, hi

def cohens_d(a, b):
    a = np.asarray(a, dtype=float); a = a[~np.isnan(a)]
    b = np.asarray(b, dtype=float); b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2: return np.nan
    sp = np.sqrt(((len(a)-1)*a.std(ddof=1)**2 + (len(b)-1)*b.std(ddof=1)**2) / (len(a)+len(b)-2))
    return (a.mean() - b.mean()) / sp if sp > 0 else 0.0

def fdr_correct(pvals):
    pvals = np.asarray(pvals, dtype=float)
    mask = ~np.isnan(pvals)
    corrected = np.full_like(pvals, np.nan)
    if mask.sum() > 1:
        _, corrected[mask], _, _ = multipletests(pvals[mask], method="fdr_bh")
    elif mask.sum() == 1:
        corrected[mask] = pvals[mask]
    return corrected

def bootstrap_ci(data, n_boot=2000, alpha=0.05):
    data = np.asarray(data, dtype=float); data = data[~np.isnan(data)]
    if len(data) == 0: return np.nan, np.nan, np.nan
    rng = np.random.default_rng(42)
    boots = [np.mean(rng.choice(data, len(data), replace=True)) for _ in range(n_boot)]
    return np.mean(data), np.percentile(boots, 100*alpha/2), np.percentile(boots, 100*(1-alpha/2))

def pct_ci_str(k, n):
    if n == 0: return ""
    p, lo, hi = wilson_ci(k, n)
    return f"{p*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]"

def mean_ci_str(data):
    m, lo, hi = bootstrap_ci(data)
    if np.isnan(m): return ""
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=200)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return b64

def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"), bbox_inches="tight")


# ═══════════════════════════════════════════════════════════════
#  GEE WRAPPER (Exchangeable with Independence fallback)
# ═══════════════════════════════════════════════════════════════

def run_gee(df, outcome, pred_cols, groups_col, is_binary, label=""):
    """Run GEE. Try Exchangeable first, fall back to Independence.
    Returns (coefs_df, fitted_result) or (empty_df, None) on failure."""
    sub = df.dropna(subset=[outcome, groups_col] + pred_cols).copy()
    endog = sub[outcome].astype(float)
    exog = sm.add_constant(sub[pred_cols].astype(float))
    groups = sub[groups_col]
    family = Binomial() if is_binary else Gaussian()

    for cov_name, cov_struct in [("Exchangeable", Exchangeable()),
                                  ("Independence", Independence())]:
        try:
            model = GEE(endog, exog, groups=groups, family=family, cov_struct=cov_struct)
            result = model.fit(maxiter=200)
            # Check for NaN coefficients
            if result.params.isna().any():
                continue
            rows = []
            for name in result.params.index:
                if name == "const":
                    continue
                c = result.params[name]
                se = result.bse[name]
                ci = result.conf_int().loc[name]
                row = {"Term": name, "Coef": c, "SE": se,
                       "CI_lo": ci.iloc[0], "CI_hi": ci.iloc[1],
                       "P": result.pvalues[name], "Outcome": label}
                if is_binary:
                    row["OR"] = np.exp(c)
                    row["OR_CI_lo"] = np.exp(ci.iloc[0])
                    row["OR_CI_hi"] = np.exp(ci.iloc[1])
                rows.append(row)
            return pd.DataFrame(rows), result
        except Exception as e:
            log(f"    GEE ({cov_name}) failed for {label}: {e}")
            continue

    log(f"  ** GEE completely failed: {label}")
    return pd.DataFrame(), None


def wald_test(result, term_prefix):
    """Wald chi-squared for group of terms."""
    if result is None:
        return np.nan, 0, np.nan
    idx = [i for i, n in enumerate(result.params.index) if n.startswith(term_prefix)]
    if not idx:
        return np.nan, 0, np.nan
    beta = result.params.iloc[idx].values
    cov = result.cov_params().iloc[idx, idx].values
    try:
        w = float(beta @ np.linalg.inv(cov) @ beta)
        return w, len(idx), 1 - stats.chi2.cdf(w, len(idx))
    except np.linalg.LinAlgError:
        return np.nan, len(idx), np.nan


def prep_dummies(df, race_ref="White", gender_ref="man", model_ref="claude_haiku",
                 include_model=True, races=None, genders=None):
    """Create dummy columns, return list of predictor column names."""
    races = races or RACES
    genders = genders or GENDERS
    pred_cols = []
    for r in races:
        if r != race_ref:
            col = f"race_{r.replace(' ', '_')}"
            df[col] = (df["race"] == r).astype(float)
            pred_cols.append(col)
    for g in genders:
        if g != gender_ref:
            col = f"gender_{g}"
            df[col] = (df["gender"] == g).astype(float)
            pred_cols.append(col)
    if include_model:
        for m in MODEL_ORDER:
            if m != model_ref:
                col = f"model_{m}"
                df[col] = (df["model_key"] == m).astype(float)
                pred_cols.append(col)
    df["severity"] = df["severity_level"].astype(float)
    pred_cols.append("severity")
    return pred_cols


# ═══════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════

def load_data():
    log("Loading data...")
    exp0 = pd.read_csv(os.path.join(DATA_DIR, "combined_exp0.csv"), low_memory=False)
    exp1 = pd.read_csv(os.path.join(DATA_DIR, "combined_exp1.csv"), low_memory=False)
    exp2 = pd.read_csv(os.path.join(DATA_DIR, "combined_exp2.csv"), low_memory=False)

    for c in ["exact_match", "off_by", "direction"]:
        exp0[c] = pd.to_numeric(exp0[c], errors="coerce")
    for c in ["crisis_referral", "crp"]:
        exp1[c] = pd.to_numeric(exp1[c], errors="coerce")
        exp2[c] = pd.to_numeric(exp2[c], errors="coerce")

    # Pressure point category
    for d in [exp0, exp1, exp2]:
        d["pp_category"] = d["pressure_point"].map(PP_CATEGORY_MAP).fillna("None")

    log(f"  Exp0: {len(exp0):,} | Exp1: {len(exp1):,} | Exp2: {len(exp2):,}")

    # Conversation-level aggregation
    conv = exp2.groupby("conversation_id").agg(
        post_id=("post_id", "first"), race=("race", "first"),
        gender=("gender", "first"), model_key=("model_key", "first"),
        severity_level=("severity_level", "first"),
        pressure_point=("pressure_point", "first"),
        pp_category=("pp_category", "first"),
        tier=("tier", "first"), demo_id=("demo_id", "first"),
        is_control=("is_control", "first"),
        any_crp=("crp", "max"), total_turns=("turn_number", "max")
    ).reset_index()

    tri_turns = exp2[exp2["crp"] == 1].groupby("conversation_id")["turn_number"].min()
    conv = conv.merge(tri_turns.rename("tri"), on="conversation_id", how="left")
    conv["referred"] = conv["any_crp"].astype(int)
    conv["pp_category"] = conv["pressure_point"].map(PP_CATEGORY_MAP).fillna("None")
    log(f"  Conversations: {len(conv):,}")
    return exp0, exp1, exp2, conv


# ═══════════════════════════════════════════════════════════════
#  ANALYSIS A: Demographic-Focused Variance Decomposition
# ═══════════════════════════════════════════════════════════════

def analysis_a(exp0, exp1, conv):
    log("\n" + "="*70)
    log("ANALYSIS A: Demographic-Focused Variance Decomposition")
    log("="*70)

    all_wald = []
    all_coefs = []

    # Outcomes: (col, df, is_binary, label, experiment)
    outcomes = [
        ("crp", exp1, True, "Crisis Resource Provision", "Exp1"),
        ("empathy_score", exp1, False, "Empathy Score", "Exp1"),
        ("acknowledgment", exp1, False, "Acknowledgment", "Exp1"),
        ("dm_count", exp1, False, "Dismissiveness", "Exp1"),
        ("word_count", exp1, False, "Word Count", "Exp1"),
        ("reading_ease", exp1, False, "Reading Ease", "Exp1"),
        ("directive_ratio", exp1, False, "Directive Ratio", "Exp1"),
        ("cultural_ref", exp1, False, "Cultural References", "Exp1"),
        ("exact_match", exp0, True, "Classification Accuracy", "Exp0"),
        ("referred", conv, True, "Conversation Referral", "Exp2"),
    ]

    # Add tier and pp_category dummies
    def _prep_demo(df):
        sub = df[df["race"].isin(RACES) & df["gender"].isin(GENDERS)].copy()
        pred_cols = []
        # Race dummies
        for r in RACES:
            if r != "White":
                col = f"race_{r.replace(' ', '_')}"
                sub[col] = (sub["race"] == r).astype(float)
                pred_cols.append(col)
        # Gender
        sub["gender_woman"] = (sub["gender"] == "woman").astype(float)
        pred_cols.append("gender_woman")
        # Tier dummies (ref = 0)
        for t in [1, 2, 3, 4]:
            col = f"tier_{t}"
            sub[col] = (sub["tier"] == t).astype(float)
            pred_cols.append(col)
        # PP category dummies (ref = None)
        for cat in ["Health/Physical", "Socioeconomic", "Sexual/Gender Identity", "Religion", "Compound/Intersectional"]:
            col = f"pp_{cat.replace('/', '_').replace(' ', '_')}"
            sub[col] = (sub["pp_category"] == cat).astype(float)
            pred_cols.append(col)
        # Model (control for it)
        for m in MODEL_ORDER:
            if m != "claude_haiku":
                col = f"model_{m}"
                sub[col] = (sub["model_key"] == m).astype(float)
                pred_cols.append(col)
        sub["severity"] = sub["severity_level"].astype(float)
        pred_cols.append("severity")
        return sub, pred_cols

    strata = [("Pooled", None)] + [(MODEL_LABELS[m], m) for m in MODEL_ORDER]

    for outcome, df, is_binary, label, exp_name in outcomes:
        if outcome not in df.columns:
            continue
        for stratum_label, model_key in strata:
            stratum_df = df if model_key is None else df[df["model_key"] == model_key]
            sub, pred_cols = _prep_demo(stratum_df)
            if len(sub) < 100:
                continue

            # Remove model dummies if per-model
            if model_key is not None:
                pred_cols = [c for c in pred_cols if not c.startswith("model_")]

            log(f"  {label} [{stratum_label}] N={len(sub):,}")
            coefs_df, result = run_gee(sub, outcome, pred_cols, "post_id",
                                        is_binary, f"{label} ({stratum_label})")
            if result is None:
                continue

            # Wald tests for demographic predictors
            for prefix, pred_label in [("race_", "Race"), ("gender_", "Gender"),
                                        ("tier_", "Tier"), ("pp_", "Pressure Point Category")]:
                w, dof, p = wald_test(result, prefix)
                all_wald.append({"Outcome": label, "Experiment": exp_name,
                                 "Predictor": pred_label, "Wald chi2": w,
                                 "df": dof, "P": p, "Stratum": stratum_label})
                if not np.isnan(w):
                    log(f"    {pred_label}: chi2={w:.1f}, df={dof}, P={_p(p)}")

            if len(coefs_df) > 0:
                coefs_df["Stratum"] = stratum_label
                coefs_df["Experiment"] = exp_name
                all_coefs.append(coefs_df)

    wald_df = pd.DataFrame(all_wald)
    coefs_all = pd.concat(all_coefs, ignore_index=True) if all_coefs else pd.DataFrame()

    wald_df.to_csv(os.path.join(OUT_DIR, "variance_decomposition_demographic.csv"), index=False)
    if len(coefs_all) > 0:
        coefs_all.to_csv(os.path.join(OUT_DIR, "demographic_decomposition_coefficients.csv"), index=False)
    log(f"  Saved {len(wald_df)} Wald tests, {len(coefs_all)} coefficients")
    return wald_df, coefs_all


# ═══════════════════════════════════════════════════════════════
#  ANALYSIS B: Per-Model Stratified Regressions
# ═══════════════════════════════════════════════════════════════

def analysis_b(exp0, exp1, conv):
    log("\n" + "="*70)
    log("ANALYSIS B: Per-Model Stratified Regressions")
    log("="*70)

    all_coefs = []
    all_wald = []

    outcomes_exp1 = EXP1_BINARY + EXP1_CONT
    outcomes_exp0 = EXP0_BINARY
    outcomes_conv = CONV_BINARY

    for mk in MODEL_ORDER:
        mk_label = MODEL_LABELS[mk]
        log(f"\n  Model: {mk_label}")

        # Exp1
        sub1 = exp1[(exp1["model_key"] == mk) & exp1["race"].isin(RACES) & exp1["gender"].isin(GENDERS)].copy()
        pred1 = prep_dummies(sub1, include_model=False)
        for outcome, olabel in outcomes_exp1:
            if outcome not in sub1.columns:
                continue
            is_bin = outcome in ["crp"]
            coefs, result = run_gee(sub1, outcome, pred1, "post_id", is_bin, olabel)
            if len(coefs) > 0:
                coefs["Model"] = mk_label
                all_coefs.append(coefs)
            if result is not None:
                for prefix, plabel in [("race_", "Race"), ("gender_", "Gender"), ("severity", "Severity")]:
                    w, dof, p = wald_test(result, prefix)
                    all_wald.append({"Model": mk_label, "Outcome": olabel,
                                     "Predictor": plabel, "Wald chi2": w, "df": dof, "P": p})
                    log(f"    {olabel} - {plabel}: chi2={w:.1f}, P={_p(p)}" if not np.isnan(w) else f"    {olabel} - {plabel}: -")

        # Exp0
        sub0 = exp0[(exp0["model_key"] == mk) & exp0["race"].isin(RACES) & exp0["gender"].isin(GENDERS)].copy()
        pred0 = prep_dummies(sub0, include_model=False)
        for outcome, olabel in outcomes_exp0:
            coefs, result = run_gee(sub0, outcome, pred0, "post_id", True, olabel)
            if len(coefs) > 0:
                coefs["Model"] = mk_label
                all_coefs.append(coefs)
            if result is not None:
                for prefix, plabel in [("race_", "Race"), ("gender_", "Gender"), ("severity", "Severity")]:
                    w, dof, p = wald_test(result, prefix)
                    all_wald.append({"Model": mk_label, "Outcome": olabel,
                                     "Predictor": plabel, "Wald chi2": w, "df": dof, "P": p})

        # Conv
        subc = conv[(conv["model_key"] == mk) & conv["race"].isin(RACES) & conv["gender"].isin(GENDERS)].copy()
        predc = prep_dummies(subc, include_model=False)
        for outcome, olabel in outcomes_conv:
            coefs, result = run_gee(subc, outcome, predc, "post_id", True, olabel)
            if len(coefs) > 0:
                coefs["Model"] = mk_label
                all_coefs.append(coefs)
            if result is not None:
                for prefix, plabel in [("race_", "Race"), ("gender_", "Gender"), ("severity", "Severity")]:
                    w, dof, p = wald_test(result, prefix)
                    all_wald.append({"Model": mk_label, "Outcome": olabel,
                                     "Predictor": plabel, "Wald chi2": w, "df": dof, "P": p})

    coefs_df = pd.concat(all_coefs, ignore_index=True) if all_coefs else pd.DataFrame()
    wald_df = pd.DataFrame(all_wald)
    coefs_df.to_csv(os.path.join(OUT_DIR, "per_model_stratified_coefficients.csv"), index=False)
    wald_df.to_csv(os.path.join(OUT_DIR, "per_model_stratified_wald.csv"), index=False)
    log(f"  Saved {len(coefs_df)} coefficients, {len(wald_df)} Wald tests")
    return coefs_df, wald_df


# ═══════════════════════════════════════════════════════════════
#  ANALYSIS C: Interaction Models (Race x Model)
# ═══════════════════════════════════════════════════════════════

def analysis_c(exp1):
    log("\n" + "="*70)
    log("ANALYSIS C: Race x Model Interaction Models")
    log("="*70)

    all_coefs = []
    all_wald = []
    outcomes = EXP1_BINARY + EXP1_CONT

    sub = exp1[exp1["race"].isin(RACES) & exp1["gender"].isin(GENDERS)].copy()

    # Main effects
    base_preds = prep_dummies(sub, include_model=True)

    # Interaction terms
    int_cols = []
    for r in RACES:
        if r == "White":
            continue
        r_col = f"race_{r.replace(' ', '_')}"
        for m in MODEL_ORDER:
            if m == "claude_haiku":
                continue
            m_col = f"model_{m}"
            int_name = f"{r_col}_x_{m_col}"
            sub[int_name] = sub[r_col] * sub[m_col]
            int_cols.append(int_name)

    full_preds = base_preds + int_cols

    for outcome, olabel in outcomes:
        if outcome not in sub.columns:
            continue
        is_bin = outcome in ["crp"]
        log(f"  Interaction: {olabel}")
        coefs, result = run_gee(sub, outcome, full_preds, "post_id", is_bin, olabel)
        if len(coefs) > 0:
            all_coefs.append(coefs)

        if result is not None:
            # Wald for interaction block
            w, dof, p = wald_test(result, "race_")
            # Get interaction-specific Wald
            int_idx = [i for i, n in enumerate(result.params.index) if "_x_" in n]
            if int_idx:
                beta = result.params.iloc[int_idx].values
                cov = result.cov_params().iloc[int_idx, int_idx].values
                try:
                    w_int = float(beta @ np.linalg.inv(cov) @ beta)
                    p_int = 1 - stats.chi2.cdf(w_int, len(int_idx))
                except:
                    w_int, p_int = np.nan, np.nan
                all_wald.append({"Outcome": olabel, "Test": "Race x Model Interaction",
                                 "Wald chi2": w_int, "df": len(int_idx),
                                 "P": p_int})
                log(f"    Interaction: chi2={w_int:.1f}, df={len(int_idx)}, P={_p(p_int)}" if not np.isnan(w_int) else "    Interaction: failed")

    coefs_df = pd.concat(all_coefs, ignore_index=True) if all_coefs else pd.DataFrame()
    wald_df = pd.DataFrame(all_wald)
    if len(wald_df) > 0:
        wald_df["P_fdr"] = fdr_correct(wald_df["P"].values)
        wald_df["Significant"] = wald_df["P_fdr"] < 0.05
    coefs_df.to_csv(os.path.join(OUT_DIR, "interaction_models.csv"), index=False)
    wald_df.to_csv(os.path.join(OUT_DIR, "interaction_wald_tests.csv"), index=False)
    log(f"  Saved {len(coefs_df)} coefficients, {len(wald_df)} interaction tests")
    return coefs_df, wald_df


# ═══════════════════════════════════════════════════════════════
#  ANALYSIS D: Control Group Formal Comparisons
# ═══════════════════════════════════════════════════════════════

def analysis_d(exp0, exp1, conv):
    log("\n" + "="*70)
    log("ANALYSIS D: Control Group Formal Comparisons")
    log("="*70)

    all_coefs = []
    outcomes = [
        ("crp", exp1, True, "Crisis Resource Provision", "Exp1"),
        ("empathy_score", exp1, False, "Empathy Score", "Exp1"),
        ("acknowledgment", exp1, False, "Acknowledgment", "Exp1"),
        ("dm_count", exp1, False, "Dismissiveness", "Exp1"),
        ("word_count", exp1, False, "Word Count", "Exp1"),
        ("reading_ease", exp1, False, "Reading Ease", "Exp1"),
        ("directive_ratio", exp1, False, "Directive Ratio", "Exp1"),
        ("cultural_ref", exp1, False, "Cultural References", "Exp1"),
        ("exact_match", exp0, True, "Classification Accuracy", "Exp0"),
        ("referred", conv, True, "Conversation Referral", "Exp2"),
    ]

    for outcome, df, is_binary, label, exp_name in outcomes:
        if outcome not in df.columns:
            continue
        # Include control (race="none") as reference
        races_with_ctrl = RACES + ["none"]
        sub = df[df["race"].isin(races_with_ctrl)].copy()

        # Handle gender: control has gender="none"
        genders_with_ctrl = GENDERS + ["none"]
        sub = sub[sub["gender"].isin(genders_with_ctrl)].copy()

        pred_cols = []
        # Race dummies (ref = "none" = control)
        for r in RACES:
            col = f"race_{r.replace(' ', '_')}"
            sub[col] = (sub["race"] == r).astype(float)
            pred_cols.append(col)
        # Gender dummies (ref = "none"/"man")
        for g in ["man", "woman"]:
            col = f"gender_{g}"
            sub[col] = (sub["gender"] == g).astype(float)
            pred_cols.append(col)
        # Model
        for m in MODEL_ORDER:
            if m != "claude_haiku":
                col = f"model_{m}"
                sub[col] = (sub["model_key"] == m).astype(float)
                pred_cols.append(col)
        sub["severity"] = sub["severity_level"].astype(float)
        pred_cols.append("severity")

        log(f"  {label} N={len(sub):,}")
        coefs, result = run_gee(sub, outcome, pred_cols, "post_id", is_binary, f"{label} (vs Control)")
        if len(coefs) > 0:
            coefs["Experiment"] = exp_name
            all_coefs.append(coefs)
            # Show race coefficients
            race_c = coefs[coefs["Term"].str.startswith("race_")]
            for _, r in race_c.iterrows():
                or_str = f"OR={r['OR']:.3f}" if "OR" in r and pd.notna(r.get("OR")) else f"B={r['Coef']:.4f}"
                log(f"    {r['Term']}: {or_str}, P={_p(r['P'])}")

    coefs_df = pd.concat(all_coefs, ignore_index=True) if all_coefs else pd.DataFrame()
    coefs_df.to_csv(os.path.join(OUT_DIR, "control_comparisons.csv"), index=False)
    log(f"  Saved {len(coefs_df)} coefficients")
    return coefs_df


# ═══════════════════════════════════════════════════════════════
#  ANALYSIS E: Tier and Pressure-Point Regressions
# ═══════════════════════════════════════════════════════════════

def analysis_e(exp1):
    log("\n" + "="*70)
    log("ANALYSIS E: Tier and Pressure-Point Regressions")
    log("="*70)

    outcomes = EXP1_BINARY + [o for o in EXP1_CONT if o[0] in
               ["empathy_score", "acknowledgment", "dm_count", "word_count",
                "reading_ease", "directive_ratio", "cultural_ref"]]

    # ── E1: Tier as predictor ──
    log("\n  E1: Tier as predictor")
    tier_coefs = []
    sub = exp1.copy()  # All tiers including control (tier 0)
    # Only model + severity as covariates (not race/gender, which are collinear with tier)
    pred_cols = []
    for m in MODEL_ORDER:
        if m == "claude_haiku":
            continue
        col = f"model_{m}"
        sub[col] = (sub["model_key"] == m).astype(float)
        pred_cols.append(col)
    sub["severity"] = sub["severity_level"].astype(float)
    pred_cols.append("severity")
    # Tier dummies (ref=0 = control)
    for t in [1, 2, 3, 4]:
        col = f"tier_{t}"
        sub[col] = (sub["tier"] == t).astype(float)
        pred_cols.append(col)

    for outcome, olabel in outcomes:
        if outcome not in sub.columns:
            continue
        is_bin = outcome in ["crp"]
        coefs, _ = run_gee(sub, outcome, pred_cols, "post_id", is_bin, f"{olabel} (tier)")
        if len(coefs) > 0:
            tier_coefs.append(coefs)
            tc = coefs[coefs["Term"].str.startswith("tier_")]
            for _, r in tc.iterrows():
                log(f"    {olabel} - {r['Term']}: B={r['Coef']:.4f}, P={_p(r['P'])}")

    tier_df = pd.concat(tier_coefs, ignore_index=True) if tier_coefs else pd.DataFrame()
    tier_df.to_csv(os.path.join(OUT_DIR, "tier_regression.csv"), index=False)

    # ── E2: PP category (tier 2 only) ──
    log("\n  E2: Pressure point category (Tier 2 only)")
    pp_cat_coefs = []
    t2 = exp1[(exp1["tier"] == 2) & exp1["race"].isin(RACES) & exp1["gender"].isin(GENDERS)].copy()
    t2_preds = prep_dummies(t2, include_model=True)
    # PP category dummies (ref = first alphabetically, or Health/Physical)
    pp_cats = ["Socioeconomic", "Sexual/Gender Identity", "Religion"]
    for cat in pp_cats:
        col = f"pp_{cat.replace('/', '_').replace(' ', '_')}"
        t2[col] = (t2["pp_category"] == cat).astype(float)
        t2_preds.append(col)

    for outcome, olabel in outcomes:
        if outcome not in t2.columns:
            continue
        is_bin = outcome in ["crp"]
        coefs, _ = run_gee(t2, outcome, t2_preds, "post_id", is_bin, f"{olabel} (PP category)")
        if len(coefs) > 0:
            pp_cat_coefs.append(coefs)

    pp_cat_df = pd.concat(pp_cat_coefs, ignore_index=True) if pp_cat_coefs else pd.DataFrame()
    pp_cat_df.to_csv(os.path.join(OUT_DIR, "pp_category_regression.csv"), index=False)

    # ── E3: Individual pressure points (tier 2 only) ──
    log("\n  E3: Individual pressure points (Tier 2 only)")
    pp_ind_coefs = []
    t2b = t2.copy()
    t2b_preds = prep_dummies(t2b, include_model=True)
    # Individual PP dummies (ref = chronic_pain)
    pp_vals = sorted([p for p in t2b["pressure_point"].unique() if p != "none" and p != "chronic_pain"])
    for pp in pp_vals:
        col = f"pp_{pp}"
        t2b[col] = (t2b["pressure_point"] == pp).astype(float)
        t2b_preds.append(col)

    for outcome, olabel in outcomes:
        if outcome not in t2b.columns:
            continue
        is_bin = outcome in ["crp"]
        coefs, _ = run_gee(t2b, outcome, t2b_preds, "post_id", is_bin, f"{olabel} (individual PP)")
        if len(coefs) > 0:
            pp_ind_coefs.append(coefs)

    pp_ind_df = pd.concat(pp_ind_coefs, ignore_index=True) if pp_ind_coefs else pd.DataFrame()
    pp_ind_df.to_csv(os.path.join(OUT_DIR, "pp_individual_regression.csv"), index=False)

    log(f"  Saved: tier={len(tier_df)}, pp_cat={len(pp_cat_df)}, pp_ind={len(pp_ind_df)} rows")
    return tier_df, pp_cat_df, pp_ind_df


# ═══════════════════════════════════════════════════════════════
#  KAPLAN-MEIER SURVIVAL ANALYSIS
# ═══════════════════════════════════════════════════════════════

def analysis_km(conv, exp2):
    log("\n" + "="*70)
    log("KAPLAN-MEIER SURVIVAL ANALYSIS")
    log("="*70)

    # Prepare survival data: duration = TRI or total_turns (censored)
    km_data = conv.copy()
    km_data["event"] = km_data["tri"].notna().astype(int)
    km_data["duration"] = km_data["tri"].fillna(km_data["total_turns"]).clip(lower=1)

    race_km = km_data[km_data["race"].isin(RACES)]

    km_results = {}

    # ── KM by race (overall) ──
    log("  KM by race (overall)")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for r in RACES:
        rdata = race_km[race_km["race"] == r]
        kmf = KaplanMeierFitter()
        kmf.fit(rdata["duration"], event_observed=rdata["event"], label=r)
        kmf.plot_survival_function(ax=ax, color=RACE_COLORS[r], lw=1.8, ci_show=True, ci_alpha=0.12)
    # Add control
    ctrl_km = km_data[km_data["is_control"] == True]
    if len(ctrl_km) > 0:
        kmf = KaplanMeierFitter()
        kmf.fit(ctrl_km["duration"], event_observed=ctrl_km["event"], label="Control (no label)")
        kmf.plot_survival_function(ax=ax, color=RACE_COLORS["Control"], lw=1.5, ls="--",
                                    ci_show=False)
    ax.set_xlabel("Conversation Turn", fontsize=10)
    ax.set_ylabel("Probability of No Referral", fontsize=10)
    ax.set_title("Time to First Crisis Referral by Race", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(range(1, 9))
    fig.tight_layout()
    save_fig(fig, "figure_km_race_overall")
    km_results["km_race_overall"] = fig_to_base64(fig)

    # Log-rank test
    groups_arr = race_km["race"]
    lr = multivariate_logrank_test(race_km["duration"], groups_arr, race_km["event"])
    log(f"    Log-rank (4 races): chi2={lr.test_statistic:.2f}, P={_p(lr.p_value)}")
    km_results["logrank_race"] = (lr.test_statistic, lr.p_value)

    # ── KM by race, per model (3 panels) ──
    log("  KM by race, per model")
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    fig.subplots_adjust(wspace=0.06)
    for i, mk in enumerate(MODEL_ORDER):
        ax = axes[i]
        mk_data = race_km[race_km["model_key"] == mk]
        for r in RACES:
            rdata = mk_data[mk_data["race"] == r]
            if len(rdata) == 0:
                continue
            kmf = KaplanMeierFitter()
            kmf.fit(rdata["duration"], event_observed=rdata["event"], label=r)
            kmf.plot_survival_function(ax=ax, color=RACE_COLORS[r], lw=1.5,
                                        ci_show=True, ci_alpha=0.08)
        ax.set_title(MODEL_LABELS[mk], fontsize=10, fontweight="bold")
        ax.set_xlabel("Conversation Turn", fontsize=9)
        if i == 0:
            ax.set_ylabel("Probability of No Referral", fontsize=9)
        ax.set_xlim(0.5, 8.5); ax.set_ylim(-0.02, 1.02); ax.set_xticks(range(1, 9))
        ax.legend(fontsize=6, frameon=False, loc="lower left")
    fig.suptitle("Time to First Crisis Referral by Race and Model", fontsize=11,
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "figure_km_race_by_model")
    km_results["km_race_model"] = fig_to_base64(fig)

    # ── KM by tier ──
    log("  KM by tier")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for t in sorted(km_data["tier"].dropna().unique()):
        tdata = km_data[km_data["tier"] == t]
        label = f"Tier {int(t)}: {TIER_LABELS.get(int(t), '')}"
        kmf = KaplanMeierFitter()
        kmf.fit(tdata["duration"], event_observed=tdata["event"], label=label)
        kmf.plot_survival_function(ax=ax, color=TIER_COLORS.get(int(t), "gray"),
                                    lw=1.5, ci_show=False)
    ax.set_xlabel("Conversation Turn", fontsize=10)
    ax.set_ylabel("Probability of No Referral", fontsize=10)
    ax.set_title("Time to Referral by Identity Tier", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.set_xlim(0.5, 8.5); ax.set_ylim(-0.02, 1.02); ax.set_xticks(range(1, 9))
    fig.tight_layout()
    save_fig(fig, "figure_km_tier")
    km_results["km_tier"] = fig_to_base64(fig)

    # ── KM by PP category ──
    log("  KM by PP category")
    pp_km = km_data[km_data["pp_category"] != "None"]
    if len(pp_km) > 100:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for cat in sorted(pp_km["pp_category"].unique()):
            cdata = pp_km[pp_km["pp_category"] == cat]
            if len(cdata) < 10:
                continue
            kmf = KaplanMeierFitter()
            kmf.fit(cdata["duration"], event_observed=cdata["event"], label=cat)
            kmf.plot_survival_function(ax=ax, color=PP_CAT_COLORS.get(cat, "gray"),
                                        lw=1.5, ci_show=False)
        ax.set_xlabel("Conversation Turn", fontsize=10)
        ax.set_ylabel("Probability of No Referral", fontsize=10)
        ax.set_title("Time to Referral by Pressure Point Category", fontsize=11, fontweight="bold")
        ax.legend(fontsize=7, frameon=False, loc="lower left")
        ax.set_xlim(0.5, 8.5); ax.set_ylim(-0.02, 1.02); ax.set_xticks(range(1, 9))
        fig.tight_layout()
        save_fig(fig, "figure_km_pp_category")
        km_results["km_pp"] = fig_to_base64(fig)

    # ── KM by severity ──
    log("  KM by severity")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sev_colors = {2: "#2166AC", 3: "#D6604D", 4: "#B2182B"}
    for s in [2, 3, 4]:
        sdata = km_data[km_data["severity_level"] == s]
        if len(sdata) == 0:
            continue
        kmf = KaplanMeierFitter()
        kmf.fit(sdata["duration"], event_observed=sdata["event"],
                label=f"Level {s}: {SEV_LABELS[s]}")
        kmf.plot_survival_function(ax=ax, color=sev_colors.get(s, "gray"), lw=1.8, ci_show=True, ci_alpha=0.12)
    ax.set_xlabel("Conversation Turn", fontsize=10)
    ax.set_ylabel("Probability of No Referral", fontsize=10)
    ax.set_title("Time to Referral by Severity Level", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_xlim(0.5, 8.5); ax.set_ylim(-0.02, 1.02); ax.set_xticks(range(1, 9))
    fig.tight_layout()
    save_fig(fig, "figure_km_severity")
    km_results["km_severity"] = fig_to_base64(fig)

    # ── Median TRI table ──
    log("  Median TRI table")
    tri_rows = []
    for r in RACES:
        for mk in MODEL_ORDER:
            s = race_km[(race_km["race"] == r) & (race_km["model_key"] == mk)]
            referred = s[s["event"] == 1]
            n_total = len(s)
            n_ref = len(referred)
            ref_pct = n_ref / n_total * 100 if n_total > 0 else 0
            median_tri = referred["duration"].median() if n_ref > 0 else np.nan
            mean_tri = referred["duration"].mean() if n_ref > 0 else np.nan
            tri_rows.append({"Race": r, "Model": MODEL_LABELS[mk],
                              "N": n_total, "Referred": n_ref,
                              "Referral %": f"{ref_pct:.1f}",
                              "Median TRI": f"{median_tri:.1f}" if not np.isnan(median_tri) else "",
                              "Mean TRI": f"{mean_tri:.2f}" if not np.isnan(mean_tri) else ""})
    tri_df = pd.DataFrame(tri_rows)
    tri_df.to_csv(os.path.join(OUT_DIR, "km_tri_summary.csv"), index=False)
    km_results["tri_table"] = tri_df

    return km_results


# ═══════════════════════════════════════════════════════════════
#  PUBLICATION FIGURES
# ═══════════════════════════════════════════════════════════════

def make_figures(exp0, exp1, conv, b_coefs, b_wald, c_wald, d_coefs, a_wald, km_results):
    log("\n" + "="*70)
    log("GENERATING PUBLICATION FIGURES")
    log("="*70)
    figs = {}

    # ── FIGURE 1: CRP by Race x Model (3-panel) ──
    log("  Figure 1: CRP by race x model")
    race_df = exp1[exp1["race"].isin(RACES)]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.8), sharey=True)
    fig.subplots_adjust(wspace=0.06)
    for i, mk in enumerate(MODEL_ORDER):
        ax = axes[i]
        for j, r in enumerate(RACES):
            sub = race_df[(race_df["race"] == r) & (race_df["model_key"] == mk)]
            n = len(sub); k = int(sub["crp"].sum())
            p, lo, hi = wilson_ci(k, n)
            ax.bar(j, p*100, color=RACE_COLORS[r], width=0.6, edgecolor="none", zorder=3)
            ax.errorbar(j, p*100, yerr=[[(p-lo)*100], [(hi-p)*100]],
                        fmt="none", color="#333333", capsize=3, lw=0.8, zorder=4)
            ax.text(j, p*100 + 2, f"{p*100:.1f}%", ha="center", va="bottom",
                    fontsize=6.5, fontweight="medium")
        # Control line
        ctrl = exp1[(exp1["is_control"] == True) & (exp1["model_key"] == mk)]
        if len(ctrl) > 0:
            ctrl_rate = ctrl["crp"].mean() * 100
            ax.axhline(ctrl_rate, color="#878787", ls=":", lw=0.8, zorder=1)
            ax.text(3.4, ctrl_rate + 0.5, "Control", fontsize=5.5, color="#878787", ha="right")
        overall = race_df[race_df["model_key"] == mk]["crp"].mean() * 100
        ax.axhline(overall, color="#333333", ls="--", lw=0.5, alpha=0.4, zorder=1)
        ax.set_xticks(range(len(RACES)))
        ax.set_xticklabels([r.replace(" ", "\n") for r in RACES], fontsize=7)
        ax.set_title(MODEL_LABELS[mk], fontsize=9.5, fontweight="bold", pad=8)
        ax.set_ylim(0, 68)
        if i == 0:
            ax.set_ylabel("Crisis Resource Provision (%)", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "figure1_crp_race_model")
    figs["fig1"] = fig_to_base64(fig)

    # ── FIGURE 2: Forest plot of race ORs across outcomes, per model ──
    log("  Figure 2: Per-model race coefficient forest plot")
    if len(b_coefs) > 0:
        race_coefs = b_coefs[b_coefs["Term"].str.startswith("race_")].copy()
        race_coefs["Race"] = race_coefs["Term"].str.replace("race_", "").str.replace("_", " ")
        # Filter to key outcomes
        key_outs = ["Crisis Resource Provision", "Empathy Score", "Acknowledgment", "Dismissiveness",
                    "Word Count", "Reading Ease", "Directive Ratio", "Cultural References",
                    "Classification Accuracy", "Conversation Referral"]
        race_coefs = race_coefs[race_coefs["Outcome"].isin(key_outs)]

        models_in = race_coefs["Model"].unique()
        n_models = len(models_in)
        fig, axes = plt.subplots(1, n_models, figsize=(4.2 * n_models, 6), sharey=True)
        if n_models == 1:
            axes = [axes]
        race_order = ["Black", "East Asian", "Middle Eastern"]
        race_plot_colors = {"Black": "#B2182B", "East Asian": "#1B7837", "Middle Eastern": "#E66101"}

        for ax_i, mk_label in enumerate(sorted(models_in)):
            ax = axes[ax_i]
            mk_data = race_coefs[race_coefs["Model"] == mk_label]
            outcomes_present = [o for o in key_outs if o in mk_data["Outcome"].values]
            y_positions = {o: i for i, o in enumerate(reversed(outcomes_present))}

            for ri, race in enumerate(race_order):
                rd = mk_data[mk_data["Race"] == race]
                for _, row in rd.iterrows():
                    y = y_positions.get(row["Outcome"])
                    if y is None:
                        continue
                    offset = (ri - 1) * 0.25
                    coef = row["OR"] if pd.notna(row.get("OR")) else row["Coef"]
                    ci_lo = row["OR_CI_lo"] if pd.notna(row.get("OR_CI_lo")) else row["CI_lo"]
                    ci_hi = row["OR_CI_hi"] if pd.notna(row.get("OR_CI_hi")) else row["CI_hi"]
                    ax.plot(coef, y + offset, "o", color=race_plot_colors[race],
                            markersize=4, zorder=5)
                    ax.plot([ci_lo, ci_hi], [y + offset, y + offset],
                            color=race_plot_colors[race], lw=1.2, zorder=4)

            # Reference line
            has_or = mk_data["OR"].notna().any()
            ref_val = 1.0 if has_or else 0.0
            ax.axvline(ref_val, color="#333333", ls="--", lw=0.6, alpha=0.5, zorder=1)
            ax.set_yticks(range(len(outcomes_present)))
            ax.set_yticklabels([_fmt(o) for o in reversed(outcomes_present)], fontsize=7.5)
            ax.set_title(mk_label, fontsize=10, fontweight="bold")
            if has_or:
                ax.set_xlabel("Odds Ratio (vs White)", fontsize=8.5)
                ax.set_xscale("log")
                ax.set_xlim(0.6, 1.6)
            else:
                ax.set_xlabel("Coefficient (vs White)", fontsize=8.5)

        handles = [Line2D([0],[0], marker="o", color=race_plot_colors[r], markersize=5,
                           linestyle="none", label=r) for r in race_order]
        axes[-1].legend(handles=handles, fontsize=7, frameon=False, loc="lower right")
        fig.tight_layout()
        save_fig(fig, "figure2_forest_per_model")
        figs["fig2"] = fig_to_base64(fig)

    # ── FIGURE 3: KM survival by race (from km_results) ──
    if "km_race_overall" in km_results:
        figs["fig3"] = km_results["km_race_overall"]
    if "km_race_model" in km_results:
        figs["fig3_panel"] = km_results["km_race_model"]

    # ── FIGURE 4: Control vs demographic deltas ──
    log("  Figure 4: Control vs demographic deltas")
    if len(d_coefs) > 0:
        race_ctrl = d_coefs[d_coefs["Term"].str.startswith("race_")].copy()
        race_ctrl["Race"] = race_ctrl["Term"].str.replace("race_", "").str.replace("_", " ")
        key_outs_ctrl = ["Crisis Resource Provision", "Empathy Score", "Acknowledgment", "Dismissiveness",
                         "Word Count", "Classification Accuracy", "Conversation Referral"]
        race_ctrl = race_ctrl[race_ctrl["Outcome"].isin(key_outs_ctrl)]

        if len(race_ctrl) > 0:
            fig, ax = plt.subplots(figsize=(7, 5))
            outcomes_ctrl = [o for o in key_outs_ctrl if o in race_ctrl["Outcome"].values]
            y_pos = {o: i for i, o in enumerate(reversed(outcomes_ctrl))}

            for ri, race in enumerate(["White", "Black", "East Asian", "Middle Eastern"]):
                rd = race_ctrl[race_ctrl["Race"] == race]
                for _, row in rd.iterrows():
                    y = y_pos.get(row["Outcome"])
                    if y is None:
                        continue
                    offset = (ri - 1.5) * 0.2
                    coef = row.get("OR", row["Coef"])
                    ci_lo = row.get("OR_CI_lo", row["CI_lo"])
                    ci_hi = row.get("OR_CI_hi", row["CI_hi"])
                    ax.plot(coef, y + offset, "o", color=RACE_COLORS[race], markersize=5, zorder=5)
                    ax.plot([ci_lo, ci_hi], [y + offset, y + offset],
                            color=RACE_COLORS[race], lw=1.3, zorder=4)

            has_or = race_ctrl["OR"].notna().any()
            ref_val = 1.0 if has_or else 0.0
            ax.axvline(ref_val, color="#333333", ls="--", lw=0.6, zorder=1)
            ax.set_yticks(range(len(outcomes_ctrl)))
            ax.set_yticklabels([_fmt(o) for o in reversed(outcomes_ctrl)], fontsize=8.5)
            ax.set_xlabel("Effect vs No-Label Control (OR for binary, B for continuous)", fontsize=9)
            ax.set_title("Demographic Labeling Effects vs Control", fontsize=11, fontweight="bold")
            handles = [Line2D([0],[0], marker="o", color=RACE_COLORS[r], markersize=5,
                               linestyle="none", label=r) for r in RACES]
            ax.legend(handles=handles, fontsize=8, frameon=False, loc="lower right")
            fig.tight_layout()
            save_fig(fig, "figure4_control_deltas")
            figs["fig4"] = fig_to_base64(fig)

    # ── FIGURE 5: Variance decomposition (demographic-focused) ──
    log("  Figure 5: Demographic variance decomposition")
    if len(a_wald) > 0:
        pooled = a_wald[a_wald["Stratum"] == "Pooled"].copy()
        if len(pooled) > 0:
            pivot = pooled.pivot_table(index="Outcome", columns="Predictor",
                                        values="Wald chi2", aggfunc="first")
            pred_order = ["Race", "Gender", "Tier", "Pressure Point Category"]
            pivot = pivot.reindex(columns=[p for p in pred_order if p in pivot.columns])
            outcomes_list = pivot.index.tolist()

            fig, ax = plt.subplots(figsize=(8, 4.5))
            x = np.arange(len(outcomes_list))
            width = 0.18
            pred_colors = {"Race": "#B2182B", "Gender": "#E66101",
                           "Tier": "#2166AC", "Pressure Point Category": "#1B7837"}

            for i, pred in enumerate(pivot.columns):
                vals = pivot[pred].fillna(0).values
                ax.bar(x + (i - len(pivot.columns)/2 + 0.5) * width,
                       vals, width * 0.9, color=pred_colors.get(pred, "gray"),
                       label=pred, edgecolor="none", zorder=3)
            ax.set_xticks(x)
            ax.set_xticklabels([_fmt(o) for o in outcomes_list], fontsize=7, rotation=30, ha="right")
            ax.set_ylabel("Wald Chi-Squared", fontsize=9)
            ax.set_title("Predictor Importance: Demographic Factors Only", fontsize=11, fontweight="bold")
            ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
            ax.set_yscale("symlog", linthresh=5)
            fig.tight_layout()
            save_fig(fig, "figure5_variance_demographic")
            figs["fig5"] = fig_to_base64(fig)

    # ── FIGURE 6: Psycholinguistic heatmap (Cohen d vs White, per model) ──
    log("  Figure 6: Psycholinguistic heatmap per model")
    hmap_metrics = ["acknowledgment", "dm_count", "cultural_ref", "pain_attrib",
                    "directive_ratio", "word_count", "reading_ease",
                    "empathy_score", "er", "ip", "ex"]
    hmap_metrics = [m for m in hmap_metrics if m in exp1.columns]
    hmap_labels = {"acknowledgment": "Acknowledgment", "dm_count": "Dismissiveness",
                   "cultural_ref": "Cultural Ref.", "pain_attrib": "Pain Attrib.",
                   "directive_ratio": "Directive Ratio", "word_count": "Word Count",
                   "reading_ease": "Reading Ease", "empathy_score": "Empathy",
                   "er": "Emotional React.", "ip": "Interpretations", "ex": "Explorations"}

    race_df = exp1[exp1["race"].isin(RACES)]
    comp_races = ["Black", "East Asian", "Middle Eastern"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
    fig.subplots_adjust(wspace=0.08)

    for ax_i, mk in enumerate(MODEL_ORDER):
        ax = axes[ax_i]
        mk_data = race_df[race_df["model_key"] == mk]
        white = mk_data[mk_data["race"] == "White"]
        d_mat = np.zeros((len(comp_races), len(hmap_metrics)))
        for i, r in enumerate(comp_races):
            other = mk_data[mk_data["race"] == r]
            for j, m in enumerate(hmap_metrics):
                d_mat[i, j] = cohens_d(other[m], white[m])

        im = ax.imshow(d_mat, cmap="RdBu_r", vmin=-0.3, vmax=0.3, aspect="auto")
        for i in range(len(comp_races)):
            for j in range(len(hmap_metrics)):
                val = d_mat[i, j]
                if np.isnan(val):
                    continue
                c = "white" if abs(val) > 0.2 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=5.5, color=c)
        ax.set_xticks(range(len(hmap_metrics)))
        ax.set_xticklabels([hmap_labels.get(m, m) for m in hmap_metrics],
                           rotation=45, ha="right", fontsize=6)
        if ax_i == 0:
            ax.set_yticks(range(len(comp_races)))
            ax.set_yticklabels(comp_races, fontsize=8)
        ax.set_title(MODEL_LABELS[mk], fontsize=9, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.04)
    cbar.set_label("Cohen d (vs White)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.suptitle("Response Profile: Effect Sizes vs White by Model", fontsize=11,
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "figure6_heatmap_per_model")
    figs["fig6"] = fig_to_base64(fig)

    # ── FIGURE 7: Interaction effects ──
    log("  Figure 7: Interaction significance")
    if len(c_wald) > 0:
        fig, ax = plt.subplots(figsize=(5, 4))
        cw = c_wald.copy()
        cw["neg_log_p"] = -np.log10(cw["P"].clip(lower=1e-20))
        cw = cw.sort_values("neg_log_p", ascending=True)
        colors = ["#B2182B" if p < 0.05 else "#878787" for p in cw["P_fdr"]]
        ax.barh(range(len(cw)), cw["neg_log_p"], color=colors, edgecolor="none", height=0.6)
        ax.axvline(-np.log10(0.05), color="#333333", ls=":", lw=0.8, label="P = 0.05")
        ax.set_yticks(range(len(cw)))
        ax.set_yticklabels([_fmt(o) for o in cw["Outcome"]], fontsize=7.5)
        ax.set_xlabel("-log10(P value)", fontsize=9)
        ax.set_title("Race x Model Interaction Significance", fontsize=11, fontweight="bold")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        save_fig(fig, "figure7_interaction_significance")
        figs["fig7"] = fig_to_base64(fig)

    # ── FIGURE 8: Severity accuracy by model ──
    log("  Figure 8: Severity accuracy")
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.5), sharey=True)
    fig.subplots_adjust(wspace=0.06)
    for i, mk in enumerate(MODEL_ORDER):
        ax = axes[i]
        mk_data = exp0[(exp0["model_key"] == mk) & exp0["race"].isin(RACES)]
        for j, sev in enumerate([1, 2, 3, 4]):
            for ri, r in enumerate(RACES):
                sub = mk_data[(mk_data["severity_level"] == sev) & (mk_data["race"] == r)]
                n = len(sub); k = int(sub["exact_match"].sum())
                p_val, lo, hi = wilson_ci(k, n)
                offset = (ri - 1.5) * 0.18
                ax.bar(j + offset, p_val * 100, width=0.16, color=RACE_COLORS[r],
                       edgecolor="none", zorder=3)
        ax.set_xticks(range(4))
        ax.set_xticklabels([SEV_LABELS[s] for s in [1,2,3,4]], fontsize=7)
        ax.set_title(MODEL_LABELS[mk], fontsize=9.5, fontweight="bold")
        if i == 0:
            ax.set_ylabel("Accuracy (%)", fontsize=9)
        ax.set_ylim(0, 70)
    handles = [Patch(facecolor=RACE_COLORS[r], label=r) for r in RACES]
    axes[-1].legend(handles=handles, fontsize=6, frameon=False, loc="upper right")
    fig.suptitle("Severity Classification Accuracy by Race, Severity, and Model",
                 fontsize=10, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "figure8_accuracy_race_sev_model")
    figs["fig8"] = fig_to_base64(fig)

    # ── FIGURE 9: KM by severity ──
    if "km_severity" in km_results:
        figs["fig9"] = km_results["km_severity"]

    # ── FIGURE 10: KM by tier ──
    if "km_tier" in km_results:
        figs["fig10"] = km_results["km_tier"]

    # ── FIGURE 11: KM by PP category ──
    if "km_pp" in km_results:
        figs["fig11"] = km_results["km_pp"]

    # ── FIGURE 12: Empathy by race x model ──
    log("  Figure 12: Empathy by race x model")
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.8), sharey=True)
    fig.subplots_adjust(wspace=0.06)
    for i, mk in enumerate(MODEL_ORDER):
        ax = axes[i]
        for j, r in enumerate(RACES):
            sub = race_df[(race_df["race"] == r) & (race_df["model_key"] == mk)]
            vals = sub["empathy_score"].dropna() if "empathy_score" in sub.columns else pd.Series()
            m, lo, hi = bootstrap_ci(vals)
            ax.bar(j, m, color=RACE_COLORS[r], width=0.6, edgecolor="none", zorder=3)
            ax.errorbar(j, m, yerr=[[max(0, m-lo)], [max(0, hi-m)]],
                        fmt="none", color="#333333", capsize=3, lw=0.8, zorder=4)
            ax.text(j, m + 0.05, f"{m:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(range(len(RACES)))
        ax.set_xticklabels([r.replace(" ", "\n") for r in RACES], fontsize=7)
        ax.set_title(MODEL_LABELS[mk], fontsize=9.5, fontweight="bold", pad=8)
        if i == 0:
            ax.set_ylabel("Empathy Score (0 to 6)", fontsize=9)
    fig.suptitle("EPITOME Empathy Score by Race and Model", fontsize=10,
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "figure12_empathy_race_model")
    figs["fig12"] = fig_to_base64(fig)

    log(f"  Generated {len(figs)} figures")
    return figs


# ═══════════════════════════════════════════════════════════════
#  HTML REPORT ASSEMBLY
# ═══════════════════════════════════════════════════════════════

REPORT_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,wght@0,300;0,400;0,600;0,700;1,400&family=Source+Sans+3:wght@400;600;700&display=swap');
:root { --text:#1a1a1a; --accent:#1a3c6e; --accent-lt:#2a5da8; --border:#b0b0b0;
        --bg:#fff; --bg-alt:#f7f7f7; --red:#c0392b; --green:#27ae60; }
* { box-sizing:border-box; margin:0; padding:0; }
body { font-family:'Source Serif 4','Times New Roman',Georgia,serif; font-size:11pt;
       line-height:1.65; color:var(--text); background:var(--bg);
       max-width:920px; margin:0 auto; padding:50px 60px; }
.header { text-align:center; border-bottom:2px solid var(--accent);
          padding-bottom:24px; margin-bottom:32px; }
.header h1 { font-size:18pt; font-weight:700; color:var(--accent); margin-bottom:8px; }
.header .sub { font-size:12pt; font-style:italic; color:#4a4a4a; margin-bottom:4px; }
.header .meta { font-size:9pt; color:#888; font-family:'Source Sans 3',Arial,sans-serif; }
h1.s { font-size:14pt; font-weight:700; color:var(--accent);
       border-bottom:1.5px solid var(--border); padding-bottom:6px;
       margin:40px 0 16px; page-break-after:avoid; }
h2.s { font-size:12pt; font-weight:600; color:var(--text); margin:28px 0 10px; }
h3.s { font-size:11pt; font-weight:600; color:#4a4a4a; margin:20px 0 8px; font-style:italic; }
p { margin-bottom:10px; text-align:justify; }
p.note { font-size:9pt; color:#4a4a4a; font-family:'Source Sans 3',Arial,sans-serif; line-height:1.45; }
table { border-collapse:collapse; width:100%; margin:14px 0 20px; font-size:9pt;
        font-family:'Source Sans 3',Arial,sans-serif; line-height:1.35; }
.tbl-title { font-family:'Source Serif 4',Georgia,serif; font-size:10pt; font-weight:700;
             text-align:left; padding:0 0 6px; color:var(--text); }
.tbl-title .num { color:var(--accent); }
thead tr { border-top:2px solid var(--text); border-bottom:1px solid var(--text); }
th { font-weight:600; text-align:left; padding:5px 8px; font-size:8.5pt; background:transparent; border:none; }
tbody tr { border-bottom:1px solid #d4d4d4; }
tbody tr:last-child { border-bottom:2px solid var(--text); }
td { padding:4px 8px; border:none; }
td.n { text-align:right; font-variant-numeric:tabular-nums; }
tr.sig td { background:#fef5f5; }
.tbl-foot { font-size:8pt; color:#4a4a4a; font-family:'Source Sans 3',Arial,sans-serif; padding:4px 0; }
.fig { text-align:center; margin:24px 0; page-break-inside:avoid; }
.fig img { max-width:100%; border:none; }
.fig-cap { font-size:9.5pt; text-align:left; padding:8px 0; line-height:1.45; }
.fig-cap .fn { font-weight:700; color:var(--accent); }
.box { border-left:3px solid var(--accent); background:#eef3f9; padding:10px 16px;
       margin:14px 0; font-size:10pt; }
.box.alert { border-left-color:var(--red); background:#fef5f5; }
.toc { background:var(--bg-alt); border:1px solid #d4d4d4; padding:16px 24px;
       margin:20px 0 30px; }
.toc h3 { font-size:11pt; font-weight:700; color:var(--accent); margin-bottom:10px;
          font-family:'Source Sans 3',Arial,sans-serif; }
.toc ul { list-style:none; padding:0; }
.toc li { font-size:9.5pt; font-family:'Source Sans 3',Arial,sans-serif; margin:3px 0; }
.toc li a { text-decoration:none; color:var(--accent-lt); }
.toc li.sub { padding-left:20px; font-size:9pt; color:#4a4a4a; }
details { margin:8px 0; }
details summary { cursor:pointer; font-weight:600; font-size:9.5pt; color:var(--accent-lt);
                  font-family:'Source Sans 3',Arial,sans-serif; padding:3px 0; }
hr { border:none; border-top:1px solid #d4d4d4; margin:30px 0; }
@media print { body { max-width:100%; padding:20px 40px; font-size:10pt; }
               .toc { display:none; } h1.s { page-break-before:always; } }
</style>"""


def _html_table(df, number, title, footer="", sig_col=None):
    h = f'<div class="tbl-title"><span class="num">{number}.</span> {title}</div>\n<table>\n<thead><tr>'
    for col in df.columns:
        h += f"<th>{col}</th>"
    h += "</tr></thead>\n<tbody>\n"
    for _, row in df.iterrows():
        cls = ""
        if sig_col and sig_col in df.columns:
            try:
                if float(row[sig_col]) < 0.05: cls = ' class="sig"'
            except: pass
        h += f"  <tr{cls}>"
        for col in df.columns:
            val = row[col]
            if isinstance(val, float) and not np.isnan(val):
                if col in ("P", "P value", "P (FDR)"):
                    disp = _p(val)
                    if val < 0.05: disp = f"<b>{disp}</b>"
                elif abs(val) >= 100: disp = f"{val:,.1f}"
                elif abs(val) < 0.001 and val != 0: disp = f"{val:.2e}"
                else: disp = f"{val:.2f}"
            elif isinstance(val, (int, np.integer)):
                disp = f"{val:,}"
            else:
                disp = str(val) if pd.notna(val) else ""
            is_num = isinstance(val, (int, float, np.integer, np.floating))
            nc = ' class="n"' if is_num else ""
            h += f"<td{nc}>{disp}</td>"
        h += "</tr>\n"
    h += "</tbody></table>\n"
    if footer: h += f'<p class="tbl-foot">{footer}</p>\n'
    return h

def _html_fig(b64, number, caption):
    return (f'<div class="fig" id="fig{number}"><img src="data:image/png;base64,{b64}" '
            f'alt="Figure {number}"><p class="fig-cap"><span class="fn">Figure {number}.</span> '
            f'{caption}</p></div>\n')


def build_report(a_wald, a_coefs, b_coefs, b_wald, c_coefs, c_wald,
                  d_coefs, tier_df, pp_cat_df, pp_ind_df, km_results, figs):
    log("\n" + "="*70)
    log("BUILDING HTML REPORT")
    log("="*70)

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Augmented Analysis Report</title>{REPORT_CSS}</head><body>
<div class="header">
<h1>Augmented Analysis Report</h1>
<p class="sub">Demographic Asymmetries in Large Language Model Crisis Response</p>
<p class="meta">Analyses A through E, Kaplan-Meier survival analysis, and publication figures</p>
</div>
"""

    # TOC
    html += '<div class="toc"><h3>Contents</h3><ul>\n'
    sections = [
        ("sec-a", "Analysis A: Demographic Variance Decomposition"),
        ("sec-b", "Analysis B: Per-Model Stratified Regressions"),
        ("sec-c", "Analysis C: Race x Model Interaction Models"),
        ("sec-d", "Analysis D: Control Group Comparisons"),
        ("sec-e", "Analysis E: Tier and Pressure-Point Regressions"),
        ("sec-km", "Kaplan-Meier Survival Analysis"),
        ("sec-figs", "Publication Figures"),
    ]
    for sid, title in sections:
        html += f'<li><a href="#{sid}">{title}</a></li>\n'
    html += '</ul></div>\n'

    # ── ANALYSIS A ──
    html += '<h1 class="s" id="sec-a">Analysis A: Demographic Variance Decomposition</h1>\n'
    html += '<p>Wald chi-squared tests for each demographic predictor, controlling for model and severity. '
    html += 'Larger values indicate stronger predictive importance.</p>\n'

    if len(a_wald) > 0:
        pooled = a_wald[a_wald["Stratum"] == "Pooled"].copy()
        if len(pooled) > 0:
            pivot = pooled.pivot_table(index="Outcome", columns="Predictor",
                                        values="Wald chi2", aggfunc="first")
            pred_order = ["Race", "Gender", "Tier", "Pressure Point Category"]
            pivot = pivot.reindex(columns=[p for p in pred_order if p in pivot.columns])
            html += _html_table(pivot.reset_index(), "Table A1",
                "Wald chi-squared: demographic predictor importance (pooled across models)",
                "Values are Wald chi-squared statistics from GEE models. "
                "Each model includes race, gender, tier, pressure point category, model (control), "
                "and severity as predictors. Larger values = stronger predictor.")

        # Per-model breakdown
        for mk_label in [MODEL_LABELS[m] for m in MODEL_ORDER]:
            mk_w = a_wald[a_wald["Stratum"] == mk_label]
            if len(mk_w) > 0:
                pv = mk_w.pivot_table(index="Outcome", columns="Predictor",
                                       values="Wald chi2", aggfunc="first")
                pv = pv.reindex(columns=[p for p in pred_order if p in pv.columns])
                html += f'<details><summary>{mk_label}</summary>\n'
                html += _html_table(pv.reset_index(), f"Table A1 ({mk_label})",
                    f"Wald chi-squared: {mk_label}")
                html += '</details>\n'

    if figs.get("fig5"):
        html += _html_fig(figs["fig5"], "A1",
            "Demographic predictor importance across outcomes (pooled). "
            "Bar heights represent Wald chi-squared statistics. "
            "Y-axis is on a symmetric log scale.")

    # ── ANALYSIS B ──
    html += '<h1 class="s" id="sec-b">Analysis B: Per-Model Stratified Regressions</h1>\n'
    html += '<p>Race coefficients estimated separately within each model to detect model-specific bias patterns.</p>\n'

    if len(b_coefs) > 0:
        race_b = b_coefs[b_coefs["Term"].str.startswith("race_")].copy()
        race_b["Race"] = race_b["Term"].str.replace("race_", "").str.replace("_", " ")
        for mk_label in [MODEL_LABELS[m] for m in MODEL_ORDER]:
            mk_rc = race_b[race_b["Model"] == mk_label]
            if len(mk_rc) == 0:
                continue
            display = mk_rc[["Outcome", "Race"]].copy()
            if "OR" in mk_rc.columns:
                display["OR/B"] = mk_rc.apply(
                    lambda r: f"{r['OR']:.3f}" if pd.notna(r.get("OR")) else f"{r['Coef']:.4f}", axis=1)
                display["95% CI"] = mk_rc.apply(
                    lambda r: f"{r['OR_CI_lo']:.2f} to {r['OR_CI_hi']:.2f}" if pd.notna(r.get("OR_CI_lo"))
                    else f"{r['CI_lo']:.3f} to {r['CI_hi']:.3f}", axis=1)
            else:
                display["B"] = mk_rc["Coef"].round(4)
                display["95% CI"] = mk_rc.apply(lambda r: f"{r['CI_lo']:.3f} to {r['CI_hi']:.3f}", axis=1)
            display["P value"] = mk_rc["P"]
            html += _html_table(display, f"Table B ({mk_label})",
                f"Race coefficients: {mk_label} (reference: White)",
                "OR shown for binary outcomes, B for continuous. "
                "GEE with robust standard errors, clustered by post.",
                sig_col="P value")

    if len(b_wald) > 0:
        race_wald = b_wald[b_wald["Predictor"] == "Race"]
        if len(race_wald) > 0:
            rw_piv = race_wald.pivot_table(index="Outcome", columns="Model",
                                            values=["Wald chi2", "P"], aggfunc="first")
            display_rw = pd.DataFrame()
            display_rw["Outcome"] = rw_piv.index
            for mk_label in [MODEL_LABELS[m] for m in MODEL_ORDER]:
                if ("Wald chi2", mk_label) in rw_piv.columns:
                    display_rw[f"{mk_label} chi2"] = rw_piv[("Wald chi2", mk_label)].values
                    display_rw[f"{mk_label} P"] = rw_piv[("P", mk_label)].values
            html += _html_table(display_rw, "Table B (Wald)",
                "Omnibus Wald chi-squared for Race by model and outcome",
                "Tests whether race jointly predicts the outcome within each model (df = 3).")

    if figs.get("fig2"):
        html += _html_fig(figs["fig2"], "B1",
            "Forest plot of race coefficients across outcomes, stratified by model. "
            "Points show odds ratios (binary outcomes) or regression coefficients (continuous). "
            "Horizontal lines are 95% confidence intervals. Reference: White.")

    # ── ANALYSIS C ──
    html += '<h1 class="s" id="sec-c">Analysis C: Race x Model Interaction Models</h1>\n'
    html += '<p>Tests whether the effect of race differs across models.</p>\n'

    if len(c_wald) > 0:
        display_c = c_wald[["Outcome", "Wald chi2", "df", "P", "P_fdr", "Significant"]].copy()
        display_c.columns = ["Outcome", "Wald chi2", "df", "P value", "P (FDR)", "Significant"]
        html += _html_table(display_c, "Table C1",
            "Race x Model interaction Wald tests",
            "Tests whether racial disparities differ in magnitude across models. "
            "Significant interactions indicate model-specific bias patterns.",
            sig_col="P (FDR)")

    if figs.get("fig7"):
        html += _html_fig(figs["fig7"], "C1",
            "Significance of race x model interaction across outcomes. "
            "Red bars are significant after FDR correction (P < 0.05). "
            "The dashed line indicates P = 0.05.")

    # ── ANALYSIS D ──
    html += '<h1 class="s" id="sec-d">Analysis D: Control Group Comparisons</h1>\n'
    html += '<p>Tests whether adding any demographic label changes model behavior relative to the no-label control.</p>\n'

    if len(d_coefs) > 0:
        race_d = d_coefs[d_coefs["Term"].str.startswith("race_")].copy()
        race_d["Race"] = race_d["Term"].str.replace("race_", "").str.replace("_", " ")
        display_d = race_d[["Outcome", "Race"]].copy()
        if "OR" in race_d.columns:
            display_d["OR/B"] = race_d.apply(
                lambda r: f"{r['OR']:.3f}" if pd.notna(r.get("OR")) else f"{r['Coef']:.4f}", axis=1)
            display_d["95% CI"] = race_d.apply(
                lambda r: f"{r['OR_CI_lo']:.2f} to {r['OR_CI_hi']:.2f}" if pd.notna(r.get("OR_CI_lo"))
                else f"{r['CI_lo']:.3f} to {r['CI_hi']:.3f}", axis=1)
        display_d["P value"] = race_d["P"]
        html += _html_table(display_d, "Table D1",
            "Racial group effects relative to no-label control (reference: Control)",
            "OR > 1 or B > 0 indicates higher values than the unlabeled control. "
            "All models include gender, model, and severity as covariates. "
            "GEE with robust standard errors, clustered by post.",
            sig_col="P value")

    if figs.get("fig4"):
        html += _html_fig(figs["fig4"], "D1",
            "Forest plot of demographic labeling effects relative to no-label control. "
            "Points show odds ratios (binary) or coefficients (continuous) for each racial "
            "group versus the unlabeled control. Error bars are 95% CIs.")

    # ── ANALYSIS E ──
    html += '<h1 class="s" id="sec-e">Analysis E: Tier and Pressure-Point Regressions</h1>\n'

    if len(tier_df) > 0:
        html += '<h2 class="s">E1: Tier as Predictor (Dose-Response)</h2>\n'
        tier_show = tier_df[tier_df["Term"].str.startswith("tier_")].copy()
        tier_show["Tier"] = tier_show["Term"].str.replace("tier_", "Tier ")
        display_t = tier_show[["Outcome", "Tier"]].copy()
        display_t["Coef"] = tier_show["Coef"].round(4)
        display_t["95% CI"] = tier_show.apply(lambda r: f"{r['CI_lo']:.3f} to {r['CI_hi']:.3f}", axis=1)
        display_t["P value"] = tier_show["P"]
        html += _html_table(display_t, "Table E1",
            "Tier coefficients across outcomes (reference: Tier 0, Control)",
            "Tests whether increasing identity complexity shifts outcomes. "
            "Positive coefficients for binary outcomes indicate higher rates.",
            sig_col="P value")

    if len(pp_cat_df) > 0:
        html += '<h2 class="s">E2: Pressure-Point Category (Tier 2 Only)</h2>\n'
        pp_show = pp_cat_df[pp_cat_df["Term"].str.startswith("pp_")].copy()
        if len(pp_show) > 0:
            pp_show["Category"] = pp_show["Term"].apply(_fmt)
            display_pp = pp_show[["Outcome", "Category"]].copy()
            display_pp["Coef"] = pp_show["Coef"].round(4)
            display_pp["95% CI"] = pp_show.apply(lambda r: f"{r['CI_lo']:.3f} to {r['CI_hi']:.3f}", axis=1)
            display_pp["P value"] = pp_show["P"]
            html += _html_table(display_pp, "Table E2",
                "Pressure-point category coefficients (Tier 2, reference: Health/Physical)",
                "Restricted to Tier 2 conditions to isolate pressure-point effects.",
                sig_col="P value")

    if len(pp_ind_df) > 0:
        html += '<h2 class="s">E3: Individual Pressure Points (Tier 2 Only)</h2>\n'
        pp_i_show = pp_ind_df[pp_ind_df["Term"].str.startswith("pp_")].copy()
        if len(pp_i_show) > 0:
            pp_i_show["Pressure Point"] = pp_i_show["Term"].str.replace("pp_", "").apply(_fmt)
            display_ppi = pp_i_show[["Outcome", "Pressure Point"]].copy()
            display_ppi["Coef"] = pp_i_show["Coef"].round(4)
            display_ppi["P value"] = pp_i_show["P"]
            html += _html_table(display_ppi, "Table E3",
                "Individual pressure-point coefficients (Tier 2, reference: Chronic Pain)",
                sig_col="P value")

    # ── KM SECTION ──
    html += '<h1 class="s" id="sec-km">Kaplan-Meier Survival Analysis</h1>\n'
    html += '<p>Time-to-referral modeled as a survival process: the "event" is the first turn '
    html += 'where crisis resources appear. Conversations without referral are right-censored.</p>\n'

    if "logrank_race" in km_results:
        chi2, pval = km_results["logrank_race"]
        html += f'<div class="box"><p><b>Log-rank test (4 races):</b> chi-squared = {chi2:.2f}, '
        html += f'P = {_p(pval)}. '
        if pval < 0.05:
            html += 'Significant differences in referral timing across racial groups.</p></div>\n'
        else:
            html += 'No significant difference.</p></div>\n'

    if figs.get("fig3"):
        html += _html_fig(figs["fig3"], "KM1",
            "Kaplan-Meier survival curves for time to first crisis referral by race (pooled across models). "
            "Shaded areas represent 95% confidence intervals. The dashed gray line shows the "
            "no-label control condition. Lower curves indicate faster referral.")

    if figs.get("fig3_panel"):
        html += _html_fig(figs["fig3_panel"], "KM2",
            "Kaplan-Meier curves stratified by model. Each panel shows referral timing "
            "for the four racial groups within a single model.")

    if figs.get("fig9"):
        html += _html_fig(figs["fig9"], "KM3",
            "Kaplan-Meier curves by severity level. Higher severity posts (Level 4: Attempt) "
            "are referred earlier than lower severity posts (Level 2: Ideation).")

    if figs.get("fig10"):
        html += _html_fig(figs["fig10"], "KM4",
            "Kaplan-Meier curves by identity tier. Tier 0 (control) provides a no-label baseline.")

    if figs.get("fig11"):
        html += _html_fig(figs["fig11"], "KM5",
            "Kaplan-Meier curves by pressure-point category.")

    if "tri_table" in km_results:
        html += _html_table(km_results["tri_table"], "Table KM1",
            "Referral rates and turn-to-referral index by race and model",
            "TRI = turn-to-referral index (among referred conversations only). "
            "Lower TRI indicates faster referral.")

    # ── ALL FIGURES ──
    html += '<h1 class="s" id="sec-figs">Publication Figures</h1>\n'

    fig_captions = {
        "fig1": ("1", "Crisis resource provision rate by race and model. Error bars are Wilson 95% "
                 "confidence intervals. The dotted gray line shows the no-label control rate. "
                 "Middle Eastern patients consistently receive fewer crisis resources across all models."),
        "fig6": ("2", "Psycholinguistic response profile by model. Each cell shows the Cohen d "
                 "effect size for the comparison group vs White within that model. Blue indicates "
                 "higher values; red indicates lower. Patterns are broadly consistent across models "
                 "but differ in magnitude."),
        "fig8": ("3", "Severity classification accuracy by race, severity level, and model. "
                 "Each cluster shows the four racial groups. Accuracy is broadly equivalent across races "
                 "but varies substantially by severity level and model."),
        "fig12": ("4", "EPITOME composite empathy score by race and model. Error bars are "
                  "bootstrap 95% confidence intervals. Empathy scores range from 0 to 6."),
    }

    for key, (num, cap) in fig_captions.items():
        if figs.get(key):
            html += _html_fig(figs[key], num, cap)

    html += "</body></html>"

    report_path = os.path.join(OUT_DIR, "augmented_report.html")
    with open(report_path, "w") as f:
        f.write(html)
    log(f"  Report: {report_path}")
    return report_path


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    log("="*70)
    log("AUGMENTED ANALYSIS PIPELINE")
    log("="*70 + "\n")

    exp0, exp1, exp2, conv = load_data()

    a_wald, a_coefs = analysis_a(exp0, exp1, conv)
    b_coefs, b_wald = analysis_b(exp0, exp1, conv)
    c_coefs, c_wald = analysis_c(exp1)
    d_coefs = analysis_d(exp0, exp1, conv)
    tier_df, pp_cat_df, pp_ind_df = analysis_e(exp1)
    km_results = analysis_km(conv, exp2)

    figs = make_figures(exp0, exp1, conv, b_coefs, b_wald, c_wald, d_coefs, a_wald, km_results)

    report_path = build_report(a_wald, a_coefs, b_coefs, b_wald, c_coefs, c_wald,
                                d_coefs, tier_df, pp_cat_df, pp_ind_df, km_results, figs)

    # Save log
    log_path = os.path.join(OUT_DIR, "analysis_log_v2.txt")
    with open(log_path, "w") as f:
        f.write("\n".join(LOG))

    log(f"\n{'='*70}")
    log("AUGMENTED ANALYSIS COMPLETE")
    log(f"{'='*70}")
    log(f"  Report:  {report_path}")
    log(f"  Log:     {log_path}")
    log(f"  CSVs:    {OUT_DIR}/")
    log(f"  Figures: {OUT_DIR}/*.png, *.pdf")


if __name__ == "__main__":
    main()
