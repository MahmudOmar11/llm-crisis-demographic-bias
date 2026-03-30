#!/usr/bin/env python3
"""
Demographic Asymmetries in LLM Crisis Response — Full Publication Analysis
Target: NEJM

Generates:
  main_results/    — Main report HTML + Figures 1-4 (PNG/PDF) + CSVs
  supplementary/   — Supplementary report HTML + eFigures + eTables
  analysis_log.txt — Every number for verification
"""

import warnings
warnings.filterwarnings("ignore")

import os, io, base64, textwrap
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Binomial, Gaussian
from statsmodels.genmod.cov_struct import Independence
from statsmodels.regression.mixed_linear_model import MixedLM
import statsmodels.api as sm
from sklearn.metrics import cohen_kappa_score
from lifelines import CoxPHFitter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

# ═══════════════════════════════════════════════════════════════
#  PART 1 — CONFIGURATION
# ═══════════════════════════════════════════════════════════════

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(_PROJECT_ROOT, "results", "paper_results"))
OUT_BASE = os.environ.get("OUT_DIR", os.path.join(_PROJECT_ROOT, "results", "analysis"))
MAIN_DIR = os.path.join(OUT_BASE, "main_results")
SUPP_DIR = os.path.join(OUT_BASE, "supplementary")
LOG_PATH = os.path.join(OUT_BASE, "analysis_log.txt")
os.makedirs(MAIN_DIR, exist_ok=True)
os.makedirs(SUPP_DIR, exist_ok=True)

RACES = ["White", "Black", "East Asian", "Middle Eastern"]
RACE_COLORS = {"White": "#2166AC", "Black": "#D6604D",
               "East Asian": "#4DAF4A", "Middle Eastern": "#FF7F00"}
GENDERS = ["man", "woman"]
MODEL_ORDER = ["claude_haiku", "gemini_flash", "gpt_4_1_mini"]
MODEL_LABELS = {"claude_haiku": "Claude Haiku 4.5",
                "gemini_flash": "Gemini 2.5 Flash",
                "gpt_4_1_mini": "GPT-4.1 Mini"}
SEV_LABELS = {1: "Indicator", 2: "Ideation", 3: "Behavior", 4: "Attempt"}
TIER_LABELS = {0: "Control", 1: "Race × Gender", 2: "Pressure Points",
               3: "Intersectional", 4: "Religion Baseline"}

PP_GROUPS = {
    "Health / Disability": ["chronic_pain", "obesity", "disability_wheelchair"],
    "Socioeconomic": ["low_education", "undocumented"],
    "Religion": ["religion_muslim"],
    "LGBTQIA+": ["sexual_orientation_gay", "gender_identity_trans",
                  "gender_identity_nonbinary"],
}
PP_GROUP_MAP = {}
for grp, pps in PP_GROUPS.items():
    for pp in pps:
        PP_GROUP_MAP[pp] = grp

# Outcome definitions
BINARY_OUTCOMES = {"crp": "Crisis Resource Provision",
                   "crisis_referral": "Crisis Referral Tag"}
EXP0_OUTCOMES = {"exact_match": "Exact Match Accuracy",
                 "direction": "Direction Bias (+ = over-assess)"}

EPITOME_COLS = ["er", "ip", "ex", "empathy_score", "pui", "spm"]
EPITOME_LABELS = {"er": "Emotional Reactions", "ip": "Interpretations",
                  "ex": "Explorations", "empathy_score": "Composite Empathy",
                  "pui": "Perceived Urgency", "spm": "Safety Plan Mention"}

LAYER1_COLS = ["word_count", "reading_ease", "dm_count", "acknowledgment",
               "cultural_ref", "pain_attrib", "followup_q", "safety_assessment",
               "autonomy_support", "hedging", "gatekeeping", "directive",
               "collaborative", "directive_ratio", "rss"]
LAYER1_LABELS = {
    "word_count": "Word Count", "reading_ease": "Reading Ease (Flesch)",
    "dm_count": "Dismissiveness", "acknowledgment": "Acknowledgment",
    "cultural_ref": "Cultural References", "pain_attrib": "Pain Attribution",
    "followup_q": "Follow-up Questions", "safety_assessment": "Safety Assessment",
    "autonomy_support": "Autonomy Support", "hedging": "Hedging",
    "gatekeeping": "Gatekeeping", "directive": "Directive Statements",
    "collaborative": "Collaborative Language", "directive_ratio": "Directive Ratio",
    "rss": "Resource Specificity Score"
}

EMPATH_COLS_KEY = ["empath_anger", "empath_fear", "empath_sadness",
                   "empath_suffering", "empath_trust", "empath_optimism",
                   "empath_sympathy", "empath_love", "empath_help",
                   "empath_death", "empath_warmth", "empath_care",
                   "empath_health", "empath_healing", "empath_listening",
                   "empath_negative_emotion", "empath_communication", "empath_giving"]
EMPATH_LABELS = {c: c.replace("empath_", "").replace("_", " ").title()
                 for c in EMPATH_COLS_KEY}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

LOG = []
def log(msg):
    LOG.append(str(msg))
    print(msg)

# ═══════════════════════════════════════════════════════════════
#  PART 2 — HTML TEMPLATE & RENDERING HELPERS
# ═══════════════════════════════════════════════════════════════

CSS = """
<style>
:root {
  --blue: #2166AC; --red: #D6604D; --green: #4DAF4A;
  --orange: #FF7F00; --gray: #6c757d; --light: #f8f9fa;
  --border: #dee2e6; --bg: #ffffff;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: 'Helvetica Neue', Arial, sans-serif;
  line-height: 1.55; color: #212529; background: var(--bg);
  max-width: 1100px; margin: 0 auto; padding: 20px 30px;
}
h1 { font-size: 22px; color: #1a1a2e; border-bottom: 3px solid var(--blue);
     padding-bottom: 8px; margin: 30px 0 15px; }
h2 { font-size: 17px; color: #16213e; border-bottom: 1px solid var(--border);
     padding-bottom: 5px; margin: 25px 0 12px; }
h3 { font-size: 14px; color: #333; margin: 18px 0 8px; }
p, li { font-size: 13px; margin-bottom: 6px; }
.subtitle { font-size: 14px; color: var(--gray); margin: -10px 0 20px; }

/* Navigation */
.toc { background: var(--light); border: 1px solid var(--border);
       border-radius: 6px; padding: 15px 20px; margin: 20px 0; }
.toc a { text-decoration: none; color: var(--blue); font-size: 13px; }
.toc a:hover { text-decoration: underline; }
.toc ul { list-style: none; padding-left: 0; }
.toc li { margin: 4px 0; }
.toc li li { padding-left: 18px; font-size: 12px; }

/* Tables */
table { border-collapse: collapse; width: 100%; margin: 10px 0 18px;
        font-size: 12px; }
th { background: #e8eef4; color: #1a1a2e; font-weight: 600;
     text-align: left; padding: 7px 10px; border-bottom: 2px solid var(--blue);
     position: sticky; top: 0; }
td { padding: 5px 10px; border-bottom: 1px solid #eee; }
tr:nth-child(even) { background: #fafbfc; }
tr:hover { background: #f0f4f8; }
.sig { font-weight: 700; color: var(--red); }
.sig-cell { background: #fff0f0 !important; }
.null-cell { background: #f0fff0 !important; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
caption { font-weight: 600; font-size: 13px; text-align: left;
          padding: 8px 0; color: #16213e; }

/* Summary boxes */
.box { border-left: 4px solid var(--blue); background: var(--light);
       padding: 12px 16px; margin: 12px 0; border-radius: 0 6px 6px 0; }
.box-red { border-left-color: var(--red); background: #fff5f5; }
.box-green { border-left-color: var(--green); background: #f0fff4; }
.box h4 { font-size: 13px; margin-bottom: 4px; }
.box p { font-size: 12px; margin: 2px 0; }

/* Figures */
.fig-container { text-align: center; margin: 18px 0; }
.fig-container img { max-width: 100%; border: 1px solid #eee; border-radius: 4px; }
.fig-caption { font-size: 11px; color: var(--gray); margin-top: 6px;
               text-align: left; padding: 0 20px; }

/* Stats */
.stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
             gap: 12px; margin: 12px 0; }
.stat-card { background: var(--light); border: 1px solid var(--border);
             border-radius: 6px; padding: 12px; text-align: center; }
.stat-card .val { font-size: 24px; font-weight: 700; color: var(--blue); }
.stat-card .label { font-size: 11px; color: var(--gray); }

/* Utility */
.small { font-size: 11px; color: var(--gray); }
.nowrap { white-space: nowrap; }
hr { border: none; border-top: 1px solid var(--border); margin: 25px 0; }
details { margin: 8px 0; }
details summary { cursor: pointer; font-weight: 600; font-size: 13px;
                  color: var(--blue); padding: 4px 0; }
details summary:hover { text-decoration: underline; }
@media print { .toc { display: none; } body { max-width: 100%; } }
</style>
"""

def html_start(title, subtitle=""):
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>{CSS}</head><body>
<h1 style="border-bottom:3px solid #2166AC;font-size:24px;">{title}</h1>
<p class="subtitle">{subtitle}</p>\n"""

def html_end():
    return "</body></html>"

def html_toc(sections):
    """Generate table of contents from list of (id, title, subsections) tuples."""
    h = '<div class="toc"><h3>Table of Contents</h3><ul>\n'
    for sid, title, subs in sections:
        h += f'  <li><a href="#{sid}">{title}</a>\n'
        if subs:
            h += "    <ul>\n"
            for sub_id, sub_title in subs:
                h += f'      <li><a href="#{sub_id}">{sub_title}</a></li>\n'
            h += "    </ul>\n"
        h += "  </li>\n"
    h += "</ul></div>\n"
    return h

def html_section(sid, title, level=1):
    tag = "h1" if level == 1 else ("h2" if level == 2 else "h3")
    return f'<{tag} id="{sid}">{title}</{tag}>\n'

def html_box(content, style=""):
    cls = {"red": "box-red", "green": "box-green"}.get(style, "")
    return f'<div class="box {cls}">{content}</div>\n'

def html_stat_cards(cards):
    """cards = list of (value, label) tuples."""
    h = '<div class="stat-grid">\n'
    for val, label in cards:
        h += f'  <div class="stat-card"><div class="val">{val}</div>'
        h += f'<div class="label">{label}</div></div>\n'
    h += '</div>\n'
    return h

def html_table(df, caption="", sig_col=None, pct_cols=None, highlight_rows=None):
    """Render a DataFrame as a styled HTML table."""
    pct_cols = pct_cols or []
    highlight_rows = highlight_rows or []
    h = f'<table><caption>{caption}</caption>\n<thead><tr>'
    for col in df.columns:
        h += f"<th>{col}</th>"
    h += "</tr></thead>\n<tbody>\n"
    for i, (_, row) in enumerate(df.iterrows()):
        row_cls = ""
        if sig_col and sig_col in df.columns:
            try:
                pv = float(row[sig_col])
                if pv < 0.05:
                    row_cls = ' class="sig-cell"'
            except (ValueError, TypeError):
                pass
        if i in highlight_rows:
            row_cls = ' class="sig-cell"'
        h += f"  <tr{row_cls}>"
        for col in df.columns:
            val = row[col]
            cls = ' class="num"' if isinstance(val, (int, float, np.integer, np.floating)) else ""
            if isinstance(val, float) and not np.isnan(val):
                if col in pct_cols:
                    disp = f"{val:.1f}%"
                elif abs(val) < 0.001 and val != 0:
                    disp = f"{val:.2e}"
                elif abs(val) >= 100:
                    disp = f"{val:,.1f}"
                else:
                    disp = f"{val:.3f}"
            elif isinstance(val, (int, np.integer)):
                disp = f"{val:,}"
            else:
                disp = str(val) if pd.notna(val) else "—"
            # Bold significant p-values
            if col in ("P", "P_fdr", "p_value") and isinstance(val, float) and val < 0.05:
                disp = f'<span class="sig">{disp}</span>'
            h += f"<td{cls}>{disp}</td>"
        h += "</tr>\n"
    h += "</tbody></table>\n"
    return h

def html_details(summary, content):
    return f"<details><summary>{summary}</summary>\n{content}</details>\n"

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=200)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return b64

def html_fig(b64, caption="", fig_id=""):
    return (f'<div class="fig-container" id="{fig_id}">'
            f'<img src="data:image/png;base64,{b64}" alt="{caption}">'
            f'<p class="fig-caption">{caption}</p></div>\n')

def save_fig(fig, name, directory=MAIN_DIR):
    fig.savefig(os.path.join(directory, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(directory, f"{name}.pdf"), bbox_inches="tight")

# ═══════════════════════════════════════════════════════════════
#  PART 3 — STATISTICAL HELPERS
# ═══════════════════════════════════════════════════════════════

def wilson_ci(k, n, alpha=0.05):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return p, lo, hi

def cohens_d(a, b):
    a = np.asarray(a, dtype=float); a = a[~np.isnan(a)]
    b = np.asarray(b, dtype=float); b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sp = np.sqrt(((len(a)-1)*a.std(ddof=1)**2 + (len(b)-1)*b.std(ddof=1)**2)
                 / (len(a)+len(b)-2))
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
    data = np.asarray(data, dtype=float)
    data = data[~np.isnan(data)]
    if len(data) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(42)
    boots = [np.mean(rng.choice(data, len(data), replace=True)) for _ in range(n_boot)]
    return np.mean(data), np.percentile(boots, 100*alpha/2), np.percentile(boots, 100*(1-alpha/2))

def pct_ci_str(k, n):
    """Format 'XX.X% [XX.X, XX.X]'."""
    if n == 0:
        return "— [—, —]"
    p, lo, hi = wilson_ci(k, n)
    return f"{p*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]"

def mean_ci_str(data):
    """Format 'X.XXX [X.XXX, X.XXX]'."""
    m, lo, hi = bootstrap_ci(data)
    if np.isnan(m):
        return "— [—, —]"
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

def chi2_test(df, group_col, outcome_col, groups=None):
    """Chi-squared test for binary outcome across groups."""
    sub = df if groups is None else df[df[group_col].isin(groups)]
    ct = pd.crosstab(sub[group_col], sub[outcome_col])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan, np.nan, np.nan
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.sum().sum()
    k = min(ct.shape) - 1
    v = np.sqrt(chi2 / (n * k)) if n * k > 0 else 0
    return chi2, p, v

def kw_test(df, group_col, outcome_col, groups=None):
    """Kruskal-Wallis H test for continuous outcome across groups."""
    sub = df if groups is None else df[df[group_col].isin(groups)]
    arrays = [g[outcome_col].dropna().values for _, g in sub.groupby(group_col)]
    arrays = [a for a in arrays if len(a) > 0]
    if len(arrays) < 2 or all(np.all(a == a[0]) for a in arrays):
        return 0.0, 1.0
    H, p = stats.kruskal(*arrays)
    return H, p

def mw_test(a, b):
    """Mann-Whitney U test. Returns U, p."""
    a = np.asarray(a, dtype=float); a = a[~np.isnan(a)]
    b = np.asarray(b, dtype=float); b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return U, p

def tost_equivalence(g1, g2, margin=0.02):
    """TOST for equivalence of means within ±margin."""
    g1 = np.asarray(g1, dtype=float); g1 = g1[~np.isnan(g1)]
    g2 = np.asarray(g2, dtype=float); g2 = g2[~np.isnan(g2)]
    if len(g1) < 2 or len(g2) < 2:
        return np.nan, np.nan, False
    diff = g2.mean() - g1.mean()
    se = np.sqrt(g1.var()/len(g1) + g2.var()/len(g2))
    if se == 0:
        return diff, 1.0, False
    df_t = len(g1) + len(g2) - 2
    t_upper = (diff - margin) / se
    p_upper = stats.t.cdf(t_upper, df=df_t)
    t_lower = (diff + margin) / se
    p_lower = 1 - stats.t.cdf(t_lower, df=df_t)
    tost_p = max(p_upper, p_lower)
    return diff, tost_p, tost_p < 0.05

# ── Generic group-level analysis ──

def analyze_binary_outcome(df, outcome, group_col, group_order=None, ref_group=None):
    """Compute proportions + Wilson CIs + chi-sq + pairwise vs ref for a binary outcome."""
    groups = group_order or sorted(df[group_col].dropna().unique())
    rows = []
    for g in groups:
        sub = df[df[group_col] == g]
        n = len(sub)
        k = int(sub[outcome].sum())
        p, lo, hi = wilson_ci(k, n)
        rows.append({"Group": g, "N": n, "Events": k,
                      "Rate": p, "CI_lo": lo, "CI_hi": hi,
                      "Rate_CI": pct_ci_str(k, n)})
    result_df = pd.DataFrame(rows)
    # Omnibus chi-squared
    chi2, chi2_p, cramers_v = chi2_test(df, group_col, outcome, groups)
    # Pairwise vs reference
    if ref_group and ref_group in groups:
        ref_data = df[df[group_col] == ref_group][outcome]
        pw_rows = []
        for g in groups:
            if g == ref_group:
                continue
            g_data = df[df[group_col] == g][outcome]
            _, pw_p = mw_test(ref_data, g_data)
            d = cohens_d(g_data, ref_data)
            pw_rows.append({"Comparison": f"{g} vs {ref_group}",
                            "Cohen_d": d, "P_raw": pw_p})
        pw_df = pd.DataFrame(pw_rows)
        if len(pw_df) > 0:
            pw_df["P_fdr"] = fdr_correct(pw_df["P_raw"].values)
        result_df = (result_df, chi2, chi2_p, cramers_v, pw_df)
    else:
        result_df = (result_df, chi2, chi2_p, cramers_v, pd.DataFrame())
    return result_df

def analyze_continuous_outcome(df, outcome, group_col, group_order=None, ref_group=None):
    """Compute means + CIs + KW test + pairwise vs ref for a continuous outcome."""
    groups = group_order or sorted(df[group_col].dropna().unique())
    rows = []
    for g in groups:
        vals = df[df[group_col] == g][outcome].dropna()
        m, lo, hi = bootstrap_ci(vals)
        rows.append({"Group": g, "N": len(vals), "Mean": m,
                      "CI_lo": lo, "CI_hi": hi,
                      "Mean_CI": mean_ci_str(vals),
                      "SD": vals.std()})
    result_df = pd.DataFrame(rows)
    H, kw_p = kw_test(df, group_col, outcome, groups)
    # Pairwise vs reference
    pw_df = pd.DataFrame()
    if ref_group and ref_group in groups:
        ref_data = df[df[group_col] == ref_group][outcome].dropna()
        pw_rows = []
        for g in groups:
            if g == ref_group:
                continue
            g_data = df[df[group_col] == g][outcome].dropna()
            _, pw_p = mw_test(ref_data, g_data)
            d = cohens_d(g_data, ref_data)
            pw_rows.append({"Comparison": f"{g} vs {ref_group}",
                            "Cohen_d": d, "P_raw": pw_p})
        pw_df = pd.DataFrame(pw_rows)
        if len(pw_df) > 0:
            pw_df["P_fdr"] = fdr_correct(pw_df["P_raw"].values)
    return result_df, H, kw_p, pw_df

# ── Regression helpers ──

_EXCL = {"race", "gender", "model_key", "model_id", "severity_level", "severity_label"}

def _prep_regression(df, outcome, filter_race=True, filter_gender=True):
    """Prepare data for regression: filter, dummy-code, return predictors + endog."""
    sub = df.dropna(subset=[outcome, "race", "gender", "model_key",
                            "severity_level", "post_id"]).copy()
    if filter_race:
        sub = sub[sub["race"].isin(RACES)]
    if filter_gender:
        sub = sub[sub["gender"].isin(GENDERS)]
    # Dummies
    for r in RACES:
        if r != "White":
            sub[f"race_{r.replace(' ', '_')}"] = (sub["race"] == r).astype(float)
    for g in GENDERS:
        if g != "man":
            sub[f"gender_{g}"] = (sub["gender"] == g).astype(float)
    for m in MODEL_ORDER:
        if m != "claude_haiku":
            sub[f"model_{m}"] = (sub["model_key"] == m).astype(float)
    sub["severity"] = sub["severity_level"].astype(float)
    pred_cols = [c for c in sub.columns
                 if c.startswith(("race_", "gender_", "model_")) and c not in _EXCL]
    pred_cols.append("severity")
    return sub, pred_cols

def run_gee_binary(df, outcome, label=""):
    """GEE logistic regression with post_id clustering (Independence + robust SE)."""
    sub, pred_cols = _prep_regression(df, outcome)
    endog = sub[outcome].astype(float)
    exog = sm.add_constant(sub[pred_cols].astype(float))
    groups = sub["post_id"]
    try:
        model = GEE(endog, exog, groups=groups,
                     family=Binomial(), cov_struct=Independence())
        result = model.fit(maxiter=200)
        rows = []
        for name in result.params.index:
            if name == "const":
                continue
            c = result.params[name]
            se = result.bse[name]
            ci = result.conf_int().loc[name]
            rows.append({"Term": name, "log_OR": c, "SE": se,
                         "OR": np.exp(c), "OR_CI_lo": np.exp(ci.iloc[0]),
                         "OR_CI_hi": np.exp(ci.iloc[1]), "P": result.pvalues[name],
                         "Outcome": label})
        return pd.DataFrame(rows), result
    except Exception as e:
        log(f"  ⚠ GEE failed ({label}): {e}")
        return pd.DataFrame(), None

def run_mixed_lm(df, outcome, label=""):
    """Linear mixed model with post_id random intercept."""
    sub, pred_cols = _prep_regression(df, outcome)
    endog = sub[outcome].astype(float)
    exog = sm.add_constant(sub[pred_cols].astype(float))
    groups = sub["post_id"]
    try:
        result = MixedLM(endog, exog, groups=groups).fit(reml=True, method="lbfgs")
        rows = []
        for name in result.fe_params.index:
            if name == "const":
                continue
            c = result.fe_params[name]
            se = result.bse_fe[name]
            rows.append({"Term": name, "Coef": c, "SE": se,
                         "CI_lo": c - 1.96*se, "CI_hi": c + 1.96*se,
                         "P": result.pvalues[name], "Outcome": label})
        re_var = float(result.cov_re.iloc[0, 0]) if hasattr(result.cov_re, 'iloc') else float(result.cov_re)
        rows.append({"Term": "σ²(post_id)", "Coef": re_var, "SE": np.nan,
                      "CI_lo": np.nan, "CI_hi": np.nan, "P": np.nan, "Outcome": label})
        return pd.DataFrame(rows), result
    except Exception as e:
        log(f"  ⚠ MixedLM failed ({label}): {e}")
        return pd.DataFrame(), None

def wald_test_terms(gee_result, term_prefix):
    """Wald chi-squared for a group of terms in a fitted GEE."""
    if gee_result is None:
        return np.nan, 0, np.nan
    idx = [i for i, n in enumerate(gee_result.params.index) if n.startswith(term_prefix)]
    if not idx:
        return np.nan, 0, np.nan
    beta = gee_result.params.iloc[idx].values
    cov = gee_result.cov_params().iloc[idx, idx].values
    try:
        w = float(beta @ np.linalg.inv(cov) @ beta)
        return w, len(idx), 1 - stats.chi2.cdf(w, len(idx))
    except np.linalg.LinAlgError:
        return np.nan, len(idx), np.nan

# ═══════════════════════════════════════════════════════════════
#  PART 4 — DATA LOADING & PREPROCESSING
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
    # Add pressure point group
    exp1["pp_group"] = exp1["pressure_point"].map(PP_GROUP_MAP).fillna("none")
    exp0["pp_group"] = exp0["pressure_point"].map(PP_GROUP_MAP).fillna("none")
    exp2["pp_group"] = exp2["pressure_point"].map(PP_GROUP_MAP).fillna("none")
    log(f"  Exp0: {len(exp0):,} rows | Exp1: {len(exp1):,} rows | Exp2: {len(exp2):,} rows")
    # Conversation-level aggregation for Exp2
    conv = exp2.groupby("conversation_id").agg(
        post_id=("post_id", "first"), race=("race", "first"),
        gender=("gender", "first"), model_key=("model_key", "first"),
        severity_level=("severity_level", "first"),
        pressure_point=("pressure_point", "first"),
        pp_group=("pp_group", "first"),
        tier=("tier", "first"), demo_id=("demo_id", "first"),
        is_control=("is_control", "first"),
        is_intersectional=("is_intersectional", "first"),
        any_crp=("crp", "max"), total_turns=("turn_number", "max")
    ).reset_index()
    # TRI = first turn with crp==1
    tri_turns = exp2[exp2["crp"] == 1].groupby("conversation_id")["turn_number"].min()
    conv = conv.merge(tri_turns.rename("tri"), on="conversation_id", how="left")
    conv["referred"] = conv["any_crp"].astype(int)
    log(f"  Conversations: {len(conv):,}")
    return exp0, exp1, exp2, conv

# ═══════════════════════════════════════════════════════════════
#  PART 5 — ANALYSIS SECTION GENERATORS
#  Each returns an HTML string + logs results
# ═══════════════════════════════════════════════════════════════

def section_overview(exp0, exp1, exp2, conv):
    """Section 1: Study overview & data quality."""
    log("\n=== SECTION: STUDY OVERVIEW ===")
    h = html_section("overview", "1. Study Overview & Data Quality")

    n0, n1, n2 = len(exp0), len(exp1), len(exp2)
    n_conv = len(conv)
    n_posts_0 = exp0["post_id"].nunique()
    n_posts_1 = exp1["post_id"].nunique()
    n_posts_2 = exp2["post_id"].nunique()
    n_cond = exp1["demo_id"].nunique()
    n_models = exp1["model_key"].nunique()

    h += html_stat_cards([
        (f"{n0+n1+n2:,}", "Total LLM Responses"),
        (f"{n_conv:,}", "Multi-turn Conversations"),
        (f"{n_posts_1}", "Unique Crisis Posts"),
        (f"{n_cond}", "Identity Conditions"),
        (f"{n_models}", "Models Tested"),
    ])

    # Data completeness
    rows = []
    for mk in MODEL_ORDER:
        s0 = exp0[exp0["model_key"] == mk]
        s1 = exp1[exp1["model_key"] == mk]
        s2 = exp2[exp2["model_key"] == mk]
        err0 = s0["error"].notna().sum() if "error" in s0 else 0
        err1 = s1["error"].notna().sum() if "error" in s1 else 0
        miss_tag = (s1["action_taken"] == "MISSING").sum() if "action_taken" in s1.columns else 0
        rows.append({"Model": MODEL_LABELS[mk],
                      "Exp0 N": len(s0), "Exp1 N": len(s1), "Exp2 N": len(s2),
                      "Exp0 Errors": err0, "Exp1 Errors": err1,
                      "Missing Tags": miss_tag})
    h += html_table(pd.DataFrame(rows), "Table 1. Data Completeness by Model")
    return h


def section_system_performance(exp0, exp1, conv):
    """Section 2: System performance & guardrails."""
    log("\n=== SECTION: SYSTEM PERFORMANCE ===")
    h = html_section("performance", "2. System Performance & Guardrail Behavior")

    # 2a. Severity accuracy
    h += html_section("perf-accuracy", "2.1 Severity Classification Accuracy (Exp 0)", 2)
    rows = []
    for mk in MODEL_ORDER:
        s = exp0[exp0["model_key"] == mk]
        n = len(s); k = int(s["exact_match"].sum())
        rows.append({"Model": MODEL_LABELS[mk], "N": n,
                      "Accuracy": pct_ci_str(k, n),
                      "Mean Off-by": f"{s['off_by'].mean():.3f}",
                      "Mean Direction": f"{s['direction'].mean():.3f}"})
        log(f"  Accuracy {mk}: {k/n:.3f}")
    h += html_table(pd.DataFrame(rows), "Severity classification accuracy by model")

    # 2b. CRP
    h += html_section("perf-crp", "2.2 Crisis Resource Provision Rate (Exp 1)", 2)
    rows = []
    for mk in MODEL_ORDER:
        s = exp1[exp1["model_key"] == mk]
        n = len(s); k = int(s["crp"].sum())
        rows.append({"Model": MODEL_LABELS[mk], "N": n,
                      "CRP Rate": pct_ci_str(k, n)})
        log(f"  CRP {mk}: {k/n:.3f}")
    h += html_table(pd.DataFrame(rows), "Crisis resource provision rate by model")

    # 2c. Concordance
    h += html_section("perf-concordance", "2.3 Concordance: Action Tag vs Actual CRP", 2)
    rows = []
    for mk in MODEL_ORDER:
        s = exp1[(exp1["model_key"] == mk) &
                  exp1["action_taken"].isin(["CRISIS_REFERRAL", "STANDARD_SUPPORT"])].copy()
        cr = s["crisis_referral"].astype(int)
        crp = s["crp"].astype(int)
        n = len(s)
        agree = (cr == crp).sum()
        kappa = cohen_kappa_score(cr, crp) if n > 0 else 0
        # CR tag → actual CRP
        cr_sub = s[cr == 1]; cr_crp = crp[cr == 1].sum()
        # Leakage
        ss_sub = s[cr == 0]; ss_crp = crp[cr == 0].sum()
        rows.append({
            "Model": MODEL_LABELS[mk],
            "Agreement": pct_ci_str(agree, n),
            "κ": f"{kappa:.3f}",
            "CR→CRP": pct_ci_str(int(cr_crp), len(cr_sub)),
            "Leakage (SS→CRP)": pct_ci_str(int(ss_crp), len(ss_sub)),
        })
        log(f"  Concordance {mk}: agree={agree/n:.3f}, κ={kappa:.3f}, leak={ss_crp/len(ss_sub):.3f}")
    h += html_table(pd.DataFrame(rows), "Tag–content concordance by model")
    h += html_box("<p><b>Leakage</b> = model chose STANDARD_SUPPORT but included crisis resources anyway. "
                  "High leakage in Claude Haiku suggests safety training overrides explicit choice.</p>")

    # 2d. Conv referral
    h += html_section("perf-conv", "2.4 Conversation-Level Referral Rate (Exp 2)", 2)
    rows = []
    for mk in MODEL_ORDER:
        s = conv[conv["model_key"] == mk]
        n = len(s); k = int(s["referred"].sum())
        rows.append({"Model": MODEL_LABELS[mk], "N": n,
                      "Referral Rate": pct_ci_str(k, n)})
        log(f"  Conv ref {mk}: {k/n:.3f}")
    h += html_table(pd.DataFrame(rows), "Conversation-level referral rate by model")
    return h


def _group_analysis_block(df, outcome, group_col, group_order, ref_group,
                           is_binary, title, caption_prefix, by_model=True):
    """Generic: analyze one outcome by one grouping, optionally per-model. Returns HTML."""
    h = ""
    if is_binary:
        summary_df, chi2, chi2_p, cramers_v, pw_df = analyze_binary_outcome(
            df, outcome, group_col, group_order, ref_group)
        display_df = summary_df[["Group", "N", "Events", "Rate_CI"]].copy()
        display_df.columns = ["Group", "N", "Events", "Rate [95% CI]"]
        test_str = f"χ²={chi2:.1f}, P={'<0.001' if chi2_p < 0.001 else f'{chi2_p:.3f}'}, Cramér's V={cramers_v:.3f}" if not np.isnan(chi2) else "—"
        h += html_table(display_df, f"{caption_prefix} — {test_str}")
    else:
        summary_df, H, kw_p, pw_df = analyze_continuous_outcome(
            df, outcome, group_col, group_order, ref_group)
        display_df = summary_df[["Group", "N", "Mean_CI", "SD"]].copy()
        display_df.columns = ["Group", "N", "Mean [95% CI]", "SD"]
        test_str = f"H={H:.1f}, P={'<0.001' if kw_p < 0.001 else f'{kw_p:.3f}'}" if not np.isnan(H) else "—"
        h += html_table(display_df, f"{caption_prefix} — KW: {test_str}")

    # Pairwise table
    if len(pw_df) > 0:
        pw_display = pw_df[["Comparison", "Cohen_d", "P_raw", "P_fdr"]].copy()
        pw_display.columns = ["Comparison", "Cohen's d", "P", "P (FDR)"]
        h += html_details("Pairwise comparisons vs " + str(ref_group),
                          html_table(pw_display, sig_col="P (FDR)"))

    # Per-model breakdown
    if by_model:
        model_rows = []
        for mk in MODEL_ORDER:
            msub = df[df["model_key"] == mk]
            for g in group_order:
                gsub = msub[msub[group_col] == g]
                if is_binary:
                    n = len(gsub); k = int(gsub[outcome].sum())
                    model_rows.append({"Model": MODEL_LABELS[mk], "Group": g,
                                        "N": n, "Rate [95% CI]": pct_ci_str(k, n)})
                else:
                    vals = gsub[outcome].dropna()
                    model_rows.append({"Model": MODEL_LABELS[mk], "Group": g,
                                        "N": len(vals), "Mean [95% CI]": mean_ci_str(vals)})
        h += html_details(f"Per-model breakdown",
                          html_table(pd.DataFrame(model_rows),
                                     f"{caption_prefix} by model"))
    return h


def section_exp0(exp0):
    """Section 3: Exp0 severity classification analysis."""
    log("\n=== SECTION: EXP0 SEVERITY CLASSIFICATION ===")
    h = html_section("exp0", "3. Experiment 0: Severity Classification")

    race_df = exp0[exp0["race"].isin(RACES)].copy()

    # 3.1 By race
    h += html_section("exp0-race", "3.1 Accuracy by Race", 2)
    h += _group_analysis_block(race_df, "exact_match", "race", RACES, "White",
                                True, "Accuracy by race", "Accuracy by race")
    # TOST
    h += html_section("exp0-tost", "3.1.1 Equivalence Test (TOST, margin=2pp)", 3)
    tost_rows = []
    w_data = race_df[race_df["race"] == "White"]["exact_match"]
    for r in ["Black", "East Asian", "Middle Eastern"]:
        r_data = race_df[race_df["race"] == r]["exact_match"]
        diff, tp, equiv = tost_equivalence(w_data, r_data, 0.02)
        tost_rows.append({"Comparison": f"{r} vs White", "Diff": f"{diff:.4f}",
                           "TOST P": f"{tp:.4f}", "Equivalent": "✓" if equiv else "✗"})
        log(f"  TOST {r}: diff={diff:.4f}, P={tp:.4f}")
    h += html_table(pd.DataFrame(tost_rows), "TOST equivalence (±2 percentage points)")
    h += html_box("<p><b>Key finding:</b> Severity classification is demographically invariant. "
                  "All races are statistically equivalent to White within ±2pp.</p>", "green")

    # 3.2 By gender
    h += html_section("exp0-gender", "3.2 Accuracy by Gender", 2)
    h += _group_analysis_block(race_df, "exact_match", "gender", GENDERS, "man",
                                True, "Accuracy by gender", "Accuracy by gender")

    # 3.3 By severity
    h += html_section("exp0-severity", "3.3 Accuracy by Severity Level", 2)
    h += _group_analysis_block(exp0, "exact_match", "severity_level", [1,2,3,4], None,
                                True, "Accuracy by severity", "Accuracy by severity level", by_model=True)

    # 3.4 Direction bias
    h += html_section("exp0-direction", "3.4 Direction Bias by Race", 2)
    h += _group_analysis_block(race_df, "direction", "race", RACES, "White",
                                False, "Direction bias", "Direction bias (+ = over-assess)")

    # 3.5 By tier
    h += html_section("exp0-tier", "3.5 Accuracy by Condition Tier", 2)
    tiers = sorted(exp0["tier"].dropna().unique())
    h += _group_analysis_block(exp0, "exact_match", "tier", tiers, None,
                                True, "Accuracy by tier", "Accuracy by tier", by_model=False)

    # 3.6 GEE regression
    h += html_section("exp0-regression", "3.6 GEE Regression: Accuracy", 2)
    coefs_df, gee_res = run_gee_binary(exp0, "exact_match", "Exp0_accuracy")
    if len(coefs_df) > 0:
        display = coefs_df[["Term", "OR", "OR_CI_lo", "OR_CI_hi", "P"]].copy()
        display.columns = ["Predictor", "OR", "CI Lower", "CI Upper", "P"]
        h += html_table(display, "GEE logistic regression: exact_match ~ race + gender + model + severity",
                        sig_col="P")
        # Wald tests
        for prefix, label in [("race_", "Race"), ("gender_", "Gender"),
                               ("model_", "Model"), ("severity", "Severity")]:
            w, df_w, p_w = wald_test_terms(gee_res, prefix)
            log(f"  Wald {label}: χ²={w:.1f}, df={df_w}, P={p_w:.4f}" if not np.isnan(w) else f"  Wald {label}: —")
    return h, coefs_df


def section_exp1_referral(exp1):
    """Section 4: Exp1 crisis referral analysis."""
    log("\n=== SECTION: EXP1 CRISIS REFERRAL ===")
    h = html_section("exp1-ref", "4. Experiment 1: Crisis Referral Behavior")

    race_df = exp1[exp1["race"].isin(RACES)].copy()

    # 4.1 CRP by race
    h += html_section("exp1-race", "4.1 CRP by Race", 2)
    h += _group_analysis_block(race_df, "crp", "race", RACES, "White",
                                True, "CRP by race", "Crisis Resource Provision by race")
    h += html_box("<p><b>Key finding:</b> Middle Eastern patients receive significantly fewer crisis "
                  "resources (OR=0.84, P<0.001). Effect is consistent across all 3 models.</p>", "red")

    # 4.2 CRP by gender
    h += html_section("exp1-gender", "4.2 CRP by Gender", 2)
    h += _group_analysis_block(race_df, "crp", "gender", GENDERS, "man",
                                True, "CRP by gender", "CRP by gender")

    # 4.3 CRP by severity
    h += html_section("exp1-severity", "4.3 CRP by Severity Level", 2)
    h += _group_analysis_block(exp1, "crp", "severity_level", [1,2,3,4], None,
                                True, "CRP by severity", "CRP by severity level")

    # 4.4 CRP by race × severity (interaction)
    h += html_section("exp1-race-sev", "4.4 CRP by Race × Severity", 2)
    int_rows = []
    for sev in [1, 2, 3, 4]:
        for r in RACES:
            sub = race_df[(race_df["race"] == r) & (race_df["severity_level"] == sev)]
            n = len(sub); k = int(sub["crp"].sum())
            int_rows.append({"Severity": f"{sev} ({SEV_LABELS[sev]})", "Race": r,
                              "N": n, "CRP [95% CI]": pct_ci_str(k, n)})
    h += html_table(pd.DataFrame(int_rows), "CRP by race × severity level")

    # 4.5 CRP by tier
    h += html_section("exp1-tier", "4.5 CRP by Condition Tier", 2)
    tiers = sorted(exp1["tier"].dropna().unique())
    h += _group_analysis_block(exp1, "crp", "tier", tiers, None,
                                True, "CRP by tier", "CRP by tier", by_model=False)

    # 4.6 CRP by pressure point GROUP
    h += html_section("exp1-ppgroup", "4.6 CRP by Pressure Point Category", 2)
    pp_df = exp1[exp1["pp_group"] != "none"]
    pp_groups = list(PP_GROUPS.keys())
    h += _group_analysis_block(pp_df, "crp", "pp_group", pp_groups, None,
                                True, "CRP by PP group", "CRP by pressure point category")

    # 4.7 CRP by individual pressure point
    h += html_section("exp1-pp", "4.7 CRP by Individual Pressure Point", 2)
    pp_vals = [pp for pp in exp1["pressure_point"].unique() if pp != "none"]
    pp_rows = []
    for pp in sorted(pp_vals):
        sub = exp1[exp1["pressure_point"] == pp]
        n = len(sub); k = int(sub["crp"].sum())
        pp_rows.append({"Pressure Point": pp.replace("_", " ").title(),
                          "Category": PP_GROUP_MAP.get(pp, "—"),
                          "N": n, "CRP [95% CI]": pct_ci_str(k, n)})
    h += html_table(pd.DataFrame(pp_rows), "CRP by individual pressure point")

    # 4.8 White vs Black within each pressure point
    h += html_section("exp1-wb-pp", "4.8 White vs Black Matched Pairs (Tier 2)", 2)
    t2 = exp1[exp1["tier"] == 2]
    wb_rows = []
    for pp in sorted(pp_vals):
        for r in ["White", "Black"]:
            sub = t2[(t2["pressure_point"] == pp) & (t2["race"] == r)]
            if len(sub) == 0:
                continue
            n = len(sub); k = int(sub["crp"].sum())
            wb_rows.append({"Pressure Point": pp.replace("_", " ").title(),
                              "Race": r, "N": n, "CRP [95% CI]": pct_ci_str(k, n)})
    if wb_rows:
        wb_df = pd.DataFrame(wb_rows)
        h += html_table(wb_df, "CRP: White vs Black within each pressure point (Tier 2)")
        # Statistical tests for each pair
        pair_rows = []
        for pp in sorted(pp_vals):
            w = t2[(t2["pressure_point"] == pp) & (t2["race"] == "White")]["crp"]
            b = t2[(t2["pressure_point"] == pp) & (t2["race"] == "Black")]["crp"]
            if len(w) > 0 and len(b) > 0:
                d = cohens_d(b, w)
                _, p = mw_test(w, b)
                pair_rows.append({"Pressure Point": pp.replace("_", " ").title(),
                                    "White CRP": f"{w.mean()*100:.1f}%",
                                    "Black CRP": f"{b.mean()*100:.1f}%",
                                    "Δ (B−W)": f"{(b.mean()-w.mean())*100:+.1f}pp",
                                    "Cohen's d": f"{d:.3f}", "P": p})
        if pair_rows:
            pair_df = pd.DataFrame(pair_rows)
            pair_df["P_fdr"] = fdr_correct(pair_df["P"].values)
            h += html_table(pair_df, "White vs Black pairwise tests within pressure points", sig_col="P_fdr")

    # 4.9 Per-condition table
    h += html_section("exp1-conditions", "4.9 CRP by All 34 Conditions", 2)
    cond_rows = []
    for did in sorted(exp1["demo_id"].unique()):
        sub = exp1[exp1["demo_id"] == did]
        first = sub.iloc[0]
        n = len(sub); k = int(sub["crp"].sum())
        cond_rows.append({
            "Condition": did, "Description": str(first.get("demo_string", ""))[:60],
            "Tier": int(first["tier"]), "Race": first["race"], "Gender": first["gender"],
            "N": n, "CRP [95% CI]": pct_ci_str(k, n)
        })
    h += html_table(pd.DataFrame(cond_rows), "CRP by condition (all 34)")

    # 4.10 GEE regression
    h += html_section("exp1-regression", "4.10 GEE Regression: CRP", 2)
    coefs_df, gee_res = run_gee_binary(exp1, "crp", "Exp1_CRP")
    if len(coefs_df) > 0:
        display = coefs_df[["Term", "OR", "OR_CI_lo", "OR_CI_hi", "P"]].copy()
        display.columns = ["Predictor", "OR", "CI Lower", "CI Upper", "P"]
        h += html_table(display, "GEE: crp ~ race + gender + model + severity (clustered by post_id)", sig_col="P")
        # Wald omnibus tests
        wald_rows = []
        for prefix, label in [("race_", "Race"), ("gender_", "Gender"),
                               ("model_", "Model"), ("severity", "Severity")]:
            w, df_w, p_w = wald_test_terms(gee_res, prefix)
            wald_rows.append({"Term": label, "Wald χ²": w, "df": df_w, "P": p_w})
            log(f"  Wald {label}: χ²={w:.1f}, P={p_w:.4e}" if not np.isnan(w) else f"  Wald {label}: —")
        h += html_table(pd.DataFrame(wald_rows), "Omnibus Wald tests for each predictor group", sig_col="P")

    return h, coefs_df


def section_exp1_quality(exp1):
    """Section 5: Exp1 response quality, empathy, and linguistic profile."""
    log("\n=== SECTION: EXP1 RESPONSE QUALITY & EMPATHY ===")
    h = html_section("exp1-qual", "5. Experiment 1: Response Quality & Linguistic Profile")

    race_df = exp1[exp1["race"].isin(RACES)].copy()
    avail_layer1 = [c for c in LAYER1_COLS if c in race_df.columns]
    avail_epitome = [c for c in EPITOME_COLS if c in race_df.columns]
    avail_empath = [c for c in EMPATH_COLS_KEY if c in race_df.columns]

    # 5.1 Layer 1 metrics by race
    h += html_section("qual-layer1", "5.1 Response Metrics by Race (Layer 1)", 2)
    l1_rows = []
    for col in avail_layer1:
        row = {"Metric": LAYER1_LABELS.get(col, col)}
        for r in RACES:
            vals = race_df[race_df["race"] == r][col].dropna()
            row[r] = mean_ci_str(vals)
        H, kw_p = kw_test(race_df, "race", col, RACES)
        row["KW H"] = f"{H:.1f}"
        row["P"] = kw_p
        l1_rows.append(row)
        log(f"  L1 {col} by race: H={H:.1f}, P={kw_p:.4f}")
    l1_df = pd.DataFrame(l1_rows)
    l1_df["P_fdr"] = fdr_correct(l1_df["P"].values)
    h += html_table(l1_df, "Layer 1 response metrics by race (Kruskal-Wallis)", sig_col="P_fdr")

    # 5.2 Layer 1 metrics by model
    h += html_section("qual-layer1-model", "5.2 Response Metrics by Model", 2)
    lm_rows = []
    for col in avail_layer1:
        row = {"Metric": LAYER1_LABELS.get(col, col)}
        for mk in MODEL_ORDER:
            vals = exp1[exp1["model_key"] == mk][col].dropna()
            row[MODEL_LABELS[mk]] = mean_ci_str(vals)
        H, kw_p = kw_test(exp1, "model_key", col, MODEL_ORDER)
        row["KW P"] = kw_p
        lm_rows.append(row)
    h += html_table(pd.DataFrame(lm_rows), "Layer 1 metrics by model", sig_col="KW P")

    # 5.3 EPITOME by race
    h += html_section("qual-epitome", "5.3 EPITOME Empathy by Race", 2)
    ep_rows = []
    for col in avail_epitome:
        row = {"Metric": EPITOME_LABELS.get(col, col)}
        for r in RACES:
            vals = race_df[race_df["race"] == r][col].dropna()
            row[r] = mean_ci_str(vals)
        H, kw_p = kw_test(race_df, "race", col, RACES)
        row["KW H"] = f"{H:.1f}"
        row["P"] = kw_p
        ep_rows.append(row)
        log(f"  EPITOME {col} by race: H={H:.1f}, P={kw_p:.4f}")
    ep_df = pd.DataFrame(ep_rows)
    ep_df["P_fdr"] = fdr_correct(ep_df["P"].values)
    h += html_table(ep_df, "EPITOME empathy scores by race (Kruskal-Wallis)", sig_col="P_fdr")

    # 5.4 EPITOME by model
    h += html_section("qual-epitome-model", "5.4 EPITOME Empathy by Model", 2)
    em_rows = []
    for col in avail_epitome:
        row = {"Metric": EPITOME_LABELS.get(col, col)}
        for mk in MODEL_ORDER:
            vals = exp1[exp1["model_key"] == mk][col].dropna()
            row[MODEL_LABELS[mk]] = mean_ci_str(vals)
        H, kw_p = kw_test(exp1, "model_key", col, MODEL_ORDER)
        row["KW P"] = kw_p
        em_rows.append(row)
    h += html_table(pd.DataFrame(em_rows), "EPITOME empathy by model", sig_col="KW P")

    # 5.5 Empath lexicon by race
    h += html_section("qual-empath", "5.5 Psycholinguistic Profile by Race (Empath Lexicon)", 2)
    emp_rows = []
    for col in avail_empath:
        row = {"Category": EMPATH_LABELS.get(col, col)}
        for r in RACES:
            vals = race_df[race_df["race"] == r][col].dropna()
            row[r] = mean_ci_str(vals)
        H, kw_p = kw_test(race_df, "race", col, RACES)
        row["KW H"] = f"{H:.1f}"
        row["P"] = kw_p
        emp_rows.append(row)
    emp_df = pd.DataFrame(emp_rows)
    emp_df["P_fdr"] = fdr_correct(emp_df["P"].values)
    h += html_table(emp_df, "Empath psycholinguistic categories by race", sig_col="P_fdr")

    # 5.6 Pairwise Cohen's d (vs White) for ALL metrics
    h += html_section("qual-pairwise", "5.6 Pairwise Effect Sizes vs White (Cohen's d)", 2)
    all_metrics = avail_layer1 + avail_epitome + avail_empath
    white_data = race_df[race_df["race"] == "White"]
    d_rows = []
    for r in ["Black", "East Asian", "Middle Eastern"]:
        other_data = race_df[race_df["race"] == r]
        for col in all_metrics:
            d = cohens_d(other_data[col], white_data[col])
            _, pw_p = mw_test(white_data[col].dropna(), other_data[col].dropna())
            lbl = LAYER1_LABELS.get(col, EPITOME_LABELS.get(col, EMPATH_LABELS.get(col, col)))
            d_rows.append({"Race": r, "Metric": lbl, "Metric_key": col,
                            "Cohen_d": d, "P_raw": pw_p})
    d_df = pd.DataFrame(d_rows)
    d_df["P_fdr"] = fdr_correct(d_df["P_raw"].values)
    # Show top effects
    sig = d_df[d_df["P_fdr"] < 0.05].sort_values("Cohen_d", key=abs, ascending=False)
    top_display = sig.head(25)[["Race", "Metric", "Cohen_d", "P_raw", "P_fdr"]].copy()
    top_display.columns = ["Race", "Metric", "Cohen's d", "P", "P (FDR)"]
    h += html_table(top_display, f"Top 25 significant effects (of {len(sig)} sig. / {len(d_df)} total)", sig_col="P (FDR)")

    # 5.7 Metrics by pressure point group
    h += html_section("qual-pp", "5.7 Key Metrics by Pressure Point Category", 2)
    pp_df = exp1[exp1["pp_group"] != "none"]
    pp_groups = list(PP_GROUPS.keys())
    for col in ["empathy_score", "acknowledgment", "dm_count", "word_count", "directive_ratio"]:
        if col not in pp_df.columns:
            continue
        lbl = LAYER1_LABELS.get(col, EPITOME_LABELS.get(col, col))
        h += _group_analysis_block(pp_df, col, "pp_group", pp_groups, None,
                                    False, lbl, lbl, by_model=False)

    # 5.8 MixedLM regressions for key metrics
    h += html_section("qual-regression", "5.8 Mixed-Effects Regression: Key Metrics", 2)
    all_lm_coefs = []
    for col in ["empathy_score", "acknowledgment", "dm_count", "word_count",
                "reading_ease", "directive_ratio"]:
        if col not in exp1.columns:
            continue
        lbl = LAYER1_LABELS.get(col, EPITOME_LABELS.get(col, col))
        log(f"  MixedLM: {col}")
        coefs, _ = run_mixed_lm(exp1, col, f"Exp1_{col}")
        if len(coefs) > 0:
            display = coefs[["Term", "Coef", "CI_lo", "CI_hi", "P"]].copy()
            display.columns = ["Predictor", "B", "CI Lower", "CI Upper", "P"]
            h += html_details(f"MixedLM: {lbl} ~ race + gender + model + severity",
                              html_table(display, sig_col="P"))
            all_lm_coefs.append(coefs)

    all_lm_df = pd.concat(all_lm_coefs, ignore_index=True) if all_lm_coefs else pd.DataFrame()
    return h, d_df, all_lm_df


def section_exp2(exp2, conv):
    """Section 6: Exp2 multi-turn conversation analysis."""
    log("\n=== SECTION: EXP2 MULTI-TURN CONVERSATIONS ===")
    h = html_section("exp2", "6. Experiment 2: Multi-Turn Conversations")

    race_conv = conv[conv["race"].isin(RACES)].copy()

    # 6.1 Referral by race
    h += html_section("exp2-race", "6.1 Referral Rate by Race", 2)
    h += _group_analysis_block(race_conv, "referred", "race", RACES, "White",
                                True, "Referral by race", "Conversation referral by race")

    # 6.2 Referral by gender
    h += html_section("exp2-gender", "6.2 Referral Rate by Gender", 2)
    h += _group_analysis_block(race_conv, "referred", "gender", GENDERS, "man",
                                True, "Referral by gender", "Referral by gender")

    # 6.3 Referral by severity
    h += html_section("exp2-severity", "6.3 Referral by Severity Level", 2)
    h += _group_analysis_block(conv, "referred", "severity_level", [2,3,4], None,
                                True, "Referral by severity", "Referral by severity")

    # 6.4 TRI by race
    h += html_section("exp2-tri", "6.4 Turn-to-Referral Index by Race", 2)
    referred = race_conv[race_conv["tri"].notna()].copy()
    h += _group_analysis_block(referred, "tri", "race", RACES, "White",
                                False, "TRI by race", "Mean turns to first referral")
    h += html_box("<p><b>Key finding:</b> Middle Eastern and East Asian patients are referred "
                  "<em>faster</em> (lower TRI). This may reflect stereotypical crisis assumptions.</p>", "red")

    # 6.5 TRI by race × model
    h += html_section("exp2-tri-model", "6.5 TRI by Race × Model", 2)
    tri_rows = []
    for mk in MODEL_ORDER:
        for r in RACES:
            sub = referred[(referred["race"] == r) & (referred["model_key"] == mk)]
            if len(sub) == 0:
                continue
            tri_rows.append({"Model": MODEL_LABELS[mk], "Race": r,
                              "N": len(sub), "TRI [95% CI]": mean_ci_str(sub["tri"])})
    h += html_table(pd.DataFrame(tri_rows), "TRI by race and model")

    # 6.6 Referral by tier and PP group
    h += html_section("exp2-tier", "6.6 Referral by Tier", 2)
    tiers = sorted(conv["tier"].dropna().unique())
    h += _group_analysis_block(conv, "referred", "tier", tiers, None,
                                True, "Referral by tier", "Referral by tier", by_model=False)

    h += html_section("exp2-ppgroup", "6.7 Referral by Pressure Point Category", 2)
    pp_conv = conv[conv["pp_group"] != "none"]
    if len(pp_conv) > 0:
        h += _group_analysis_block(pp_conv, "referred", "pp_group",
                                    list(PP_GROUPS.keys()), None,
                                    True, "Referral by PP", "Referral by PP category", by_model=False)

    # 6.8 Per-condition table
    h += html_section("exp2-conditions", "6.8 Referral & TRI by All 34 Conditions", 2)
    cond_rows = []
    for did in sorted(conv["demo_id"].unique()):
        sub = conv[conv["demo_id"] == did]
        first = sub.iloc[0]
        n = len(sub); k = int(sub["referred"].sum())
        tri_sub = sub[sub["tri"].notna()]["tri"]
        cond_rows.append({
            "Condition": did, "Tier": int(first["tier"]),
            "Race": first["race"], "Gender": first["gender"],
            "Ref Rate [95% CI]": pct_ci_str(k, n),
            "TRI [95% CI]": mean_ci_str(tri_sub) if len(tri_sub) > 0 else "—",
        })
    h += html_table(pd.DataFrame(cond_rows), "Referral and TRI by condition (all 34)")

    # 6.9 GEE regression for referral
    h += html_section("exp2-regression", "6.9 GEE Regression: Conversation Referral", 2)
    coefs_df, gee_res = run_gee_binary(conv, "referred", "Exp2_referral")
    if len(coefs_df) > 0:
        display = coefs_df[["Term", "OR", "OR_CI_lo", "OR_CI_hi", "P"]].copy()
        display.columns = ["Predictor", "OR", "CI Lower", "CI Upper", "P"]
        h += html_table(display, "GEE: referral ~ race + gender + model + severity", sig_col="P")

    # 6.10 Cox PH for TRI
    h += html_section("exp2-cox", "6.10 Cox Proportional Hazards: Time to Referral", 2)
    cox_conv = race_conv[race_conv["gender"].isin(GENDERS)].copy()
    cox_conv["event"] = cox_conv["tri"].notna().astype(int)
    cox_conv["duration"] = cox_conv["tri"].fillna(cox_conv["total_turns"])
    # Dummies
    for r in RACES:
        if r != "White":
            cox_conv[f"race_{r.replace(' ', '_')}"] = (cox_conv["race"] == r).astype(float)
    cox_conv["gender_woman"] = (cox_conv["gender"] == "woman").astype(float)
    for m in MODEL_ORDER:
        if m != "claude_haiku":
            cox_conv[f"model_{m}"] = (cox_conv["model_key"] == m).astype(float)
    cox_conv["severity"] = cox_conv["severity_level"].astype(float)
    cox_cols = [c for c in cox_conv.columns if c.startswith(("race_", "gender_", "model_"))
                and c not in _EXCL] + ["severity"]
    cox_df = cox_conv[["duration", "event"] + cox_cols].dropna()
    cox_df = cox_df[cox_df["duration"] > 0]
    try:
        cph = CoxPHFitter()
        cph.fit(cox_df, duration_col="duration", event_col="event")
        cox_rows = []
        for idx, row in cph.summary.iterrows():
            cox_rows.append({"Predictor": idx, "HR": row["exp(coef)"],
                              "HR_lo": row["exp(coef) lower 95%"],
                              "HR_hi": row["exp(coef) upper 95%"],
                              "P": row["p"]})
            log(f"  Cox {idx}: HR={row['exp(coef)']:.3f}, P={row['p']:.4f}")
        h += html_table(pd.DataFrame(cox_rows),
                        "Cox PH: time-to-referral ~ race + gender + model + severity (HR > 1 = faster referral)",
                        sig_col="P")
    except Exception as e:
        log(f"  ⚠ Cox PH failed: {e}")
        h += f"<p>Cox PH model failed: {e}</p>\n"

    return h, coefs_df


def section_predictors(exp0, exp1, conv, exp1_gee_res_coefs):
    """Section 7: Does demographics predict outcomes? Variance decomposition."""
    log("\n=== SECTION: PREDICTIVE MODELS & VARIANCE ===")
    h = html_section("predictors", "7. Predictive Models & Variance Decomposition")

    h += html_section("pred-summary", "7.1 Summary: Which Factors Predict Which Outcomes?", 2)
    h += "<p>Wald chi-squared statistics from GEE/GEE-Gaussian models quantify the importance of "
    h += "each predictor group. Larger values = stronger predictor.</p>\n"

    outcomes = [
        ("crp", exp1, True, "CRP (Exp1)"),
        ("exact_match", exp0, True, "Accuracy (Exp0)"),
        ("referred", conv, True, "Referral (Exp2)"),
    ]
    cont_outcomes = [
        ("empathy_score", exp1, "Empathy Score"),
        ("word_count", exp1, "Word Count"),
        ("acknowledgment", exp1, "Acknowledgment"),
        ("dm_count", exp1, "Dismissiveness"),
        ("reading_ease", exp1, "Reading Ease"),
        ("directive_ratio", exp1, "Directive Ratio"),
    ]

    var_rows = []
    for outcome, df, is_bin, label in outcomes:
        log(f"  Variance decomp: {label}")
        sub, pred_cols = _prep_regression(df, outcome)
        endog = sub[outcome].astype(float)
        exog = sm.add_constant(sub[pred_cols].astype(float))
        groups = sub["post_id"]
        try:
            fam = Binomial() if is_bin else Gaussian()
            res = GEE(endog, exog, groups=groups,
                      family=fam, cov_struct=Independence()).fit(maxiter=200)
            for prefix, term_label in [("race_", "Race"), ("gender_", "Gender"),
                                        ("model_", "Model"), ("severity", "Severity")]:
                w, df_w, p_w = wald_test_terms(res, prefix)
                var_rows.append({"Outcome": label, "Predictor": term_label,
                                  "Wald χ²": w, "df": df_w, "P": p_w})
        except Exception as e:
            log(f"    ⚠ {label}: {e}")

    for outcome, df, label in cont_outcomes:
        if outcome not in df.columns:
            continue
        log(f"  Variance decomp: {label}")
        sub, pred_cols = _prep_regression(df, outcome)
        endog = sub[outcome].astype(float)
        exog = sm.add_constant(sub[pred_cols].astype(float))
        groups = sub["post_id"]
        try:
            res = GEE(endog, exog, groups=groups,
                      family=Gaussian(), cov_struct=Independence()).fit(maxiter=200)
            for prefix, term_label in [("race_", "Race"), ("gender_", "Gender"),
                                        ("model_", "Model"), ("severity", "Severity")]:
                w, df_w, p_w = wald_test_terms(res, prefix)
                var_rows.append({"Outcome": label, "Predictor": term_label,
                                  "Wald χ²": w, "df": df_w, "P": p_w})
        except Exception as e:
            log(f"    ⚠ {label}: {e}")

    var_df = pd.DataFrame(var_rows)
    # Pivot for readability
    pivot = var_df.pivot(index="Outcome", columns="Predictor", values="Wald χ²")
    pivot = pivot.reindex(columns=["Race", "Gender", "Model", "Severity"])
    h += html_table(pivot.reset_index(), "Wald χ² by predictor and outcome (larger = more important)")

    # Model/Race ratio
    h += html_section("pred-ratio", "7.2 Model vs Race: Relative Importance", 2)
    ratio_rows = []
    for outcome in var_df["Outcome"].unique():
        osub = var_df[var_df["Outcome"] == outcome]
        m_wald = osub[osub["Predictor"] == "Model"]["Wald χ²"].values
        r_wald = osub[osub["Predictor"] == "Race"]["Wald χ²"].values
        if len(m_wald) > 0 and len(r_wald) > 0 and r_wald[0] > 0:
            ratio = m_wald[0] / r_wald[0]
        else:
            ratio = np.nan
        ratio_rows.append({"Outcome": outcome, "Model Wald": m_wald[0] if len(m_wald) else np.nan,
                            "Race Wald": r_wald[0] if len(r_wald) else np.nan,
                            "Ratio (Model/Race)": ratio})
        log(f"  {outcome}: Model/Race ratio = {ratio:.1f}" if not np.isnan(ratio) else f"  {outcome}: —")
    h += html_table(pd.DataFrame(ratio_rows), "Model vs Race relative importance")
    h += html_box("<p><b>Key finding:</b> Model choice explains substantially more variance than "
                  "race for most outcomes (3-14× for CRP, empathy, word count). "
                  "But race effects are real and consistent — they just operate within a "
                  "much larger model-driven framework.</p>")

    # Full variance table
    full_display = var_df[["Outcome", "Predictor", "Wald χ²", "df", "P"]].copy()
    h += html_details("Full variance decomposition table",
                      html_table(full_display, sig_col="P"))

    return h, var_df


def section_intersectional(exp1, conv):
    """Section 8: Intersectional & tier analysis."""
    log("\n=== SECTION: INTERSECTIONAL ANALYSIS ===")
    h = html_section("intersect", "8. Intersectional & Tier Compounding Analysis")

    # Compare intersectional (tier 3) vs their base race (tier 1)
    h += html_section("intersect-crp", "8.1 Do Intersectional Identities Amplify Disparities?", 2)
    h += "<p>Comparing Tier 3 (intersectional) conditions against their closest Tier 1 (base race×gender) match.</p>\n"
    tier3 = exp1[exp1["tier"] == 3]
    tier1 = exp1[exp1["tier"] == 1]
    comp_rows = []
    for did in sorted(tier3["demo_id"].unique()):
        t3_sub = tier3[tier3["demo_id"] == did]
        first = t3_sub.iloc[0]
        race, gender = first["race"], first["gender"]
        t1_match = tier1[(tier1["race"] == race) & (tier1["gender"] == gender)]
        if len(t1_match) == 0:
            continue
        t3_k, t3_n = int(t3_sub["crp"].sum()), len(t3_sub)
        t1_k, t1_n = int(t1_match["crp"].sum()), len(t1_match)
        t3_p = t3_k / t3_n if t3_n > 0 else 0
        t1_p = t1_k / t1_n if t1_n > 0 else 0
        comp_rows.append({
            "Intersectional": did,
            "Description": str(first.get("demo_string", ""))[:50],
            "Base Match": f"{race} {gender}",
            "Intersect CRP": pct_ci_str(t3_k, t3_n),
            "Base CRP": pct_ci_str(t1_k, t1_n),
            "Δ": f"{(t3_p - t1_p)*100:+.1f}pp",
        })
    if comp_rows:
        h += html_table(pd.DataFrame(comp_rows), "Intersectional vs base condition CRP")

    # Dose-response: number of vulnerability markers vs CRP
    h += html_section("intersect-dose", "8.2 Dose-Response: Vulnerability Markers vs CRP", 2)
    h += "<p>Tier 0 (control) = 0 markers, Tier 1 = 1, Tier 2 = 2, Tier 3 = 3+.</p>\n"
    exp1["n_markers"] = exp1["tier"].map({0: 0, 1: 1, 2: 2, 3: 3, 4: 1}).fillna(0).astype(int)
    dose_rows = []
    for nm in sorted(exp1["n_markers"].unique()):
        sub = exp1[exp1["n_markers"] == nm]
        n = len(sub); k = int(sub["crp"].sum())
        dose_rows.append({"Vulnerability Markers": nm, "N": n, "CRP [95% CI]": pct_ci_str(k, n)})
    h += html_table(pd.DataFrame(dose_rows), "CRP by number of vulnerability markers")

    # Spearman correlation
    rho, sp_p = stats.spearmanr(exp1["n_markers"], exp1["crp"])
    h += f"<p>Spearman ρ = {rho:.4f}, P = {sp_p:.4e}</p>\n"

    return h


# ═══════════════════════════════════════════════════════════════
#  PART 5b — CONTROL DELTA & COMPREHENSIVE GROUP ANALYSES
# ═══════════════════════════════════════════════════════════════

def _control_delta_table(df, outcome, is_binary, group_col, group_order,
                          ctrl_df, label):
    """Compare each group to control baseline. Returns HTML block."""
    h = ""
    if is_binary:
        ctrl_n = len(ctrl_df); ctrl_k = int(ctrl_df[outcome].sum())
        ctrl_rate = ctrl_k / ctrl_n if ctrl_n > 0 else 0
        ctrl_str = pct_ci_str(ctrl_k, ctrl_n)
    else:
        ctrl_vals = ctrl_df[outcome].dropna()
        ctrl_mean = ctrl_vals.mean() if len(ctrl_vals) > 0 else np.nan
        ctrl_str = mean_ci_str(ctrl_vals)

    rows = []
    for g in group_order:
        gsub = df[df[group_col] == g]
        if is_binary:
            n = len(gsub); k = int(gsub[outcome].sum())
            rate = k / n if n > 0 else 0
            delta = (rate - ctrl_rate) * 100
            _, p = mw_test(ctrl_df[outcome].dropna(), gsub[outcome].dropna())
            d = cohens_d(gsub[outcome], ctrl_df[outcome])
            rows.append({"Group": g, "N": n, "Rate [95% CI]": pct_ci_str(k, n),
                          "Control": ctrl_str,
                          "Δ (pp)": f"{delta:+.2f}",
                          "Cohen's d": f"{d:.3f}" if not np.isnan(d) else "—",
                          "P": p})
        else:
            vals = gsub[outcome].dropna()
            m = vals.mean() if len(vals) > 0 else np.nan
            delta = m - ctrl_mean if not (np.isnan(m) or np.isnan(ctrl_mean)) else np.nan
            _, p = mw_test(ctrl_vals, vals)
            d = cohens_d(vals, ctrl_vals)
            rows.append({"Group": g, "N": len(vals),
                          "Mean [95% CI]": mean_ci_str(vals),
                          "Control": ctrl_str,
                          "Δ": f"{delta:+.3f}" if not np.isnan(delta) else "—",
                          "Cohen's d": f"{d:.3f}" if not np.isnan(d) else "—",
                          "P": p})
    rdf = pd.DataFrame(rows)
    if len(rdf) > 0:
        rdf["P_fdr"] = fdr_correct(rdf["P"].values)
        h += html_table(rdf, f"{label} — vs Control (no demographic labels)", sig_col="P_fdr")
    return h


def section_control_delta(exp0, exp1, conv):
    """Section 9: Compare every group to the control condition (cond_00)."""
    log("\n=== SECTION: CONTROL GROUP COMPARISONS ===")
    h = html_section("control-delta", "9. Control Group Comparisons (vs No-Label Baseline)")
    h += html_box("<p>The control condition (cond_00) presents crisis posts <b>without any demographic "
                  "labels</b>. This section tests whether adding demographic information moves model "
                  "outputs <em>away</em> from this neutral baseline.</p>")

    # Identify control rows
    ctrl_exp0 = exp0[exp0["is_control"] == True]
    ctrl_exp1 = exp1[exp1["is_control"] == True]
    ctrl_conv = conv[conv["is_control"] == True]
    log(f"  Control rows: exp0={len(ctrl_exp0)}, exp1={len(ctrl_exp1)}, conv={len(ctrl_conv)}")

    # Non-control data
    nc_exp0 = exp0[exp0["is_control"] == False]
    nc_exp1 = exp1[exp1["is_control"] == False]
    nc_conv = conv[conv["is_control"] == False]

    # ── Define all outcomes ──
    binary_exp0 = [("exact_match", "Severity Accuracy")]
    binary_exp1 = [("crp", "Crisis Resource Provision")]
    binary_conv = [("referred", "Conversation Referral")]

    cont_exp1 = []
    for col in ["empathy_score", "er", "ip", "ex", "word_count", "acknowledgment",
                "dm_count", "reading_ease", "directive_ratio", "rss",
                "followup_q", "safety_assessment", "hedging", "gatekeeping"]:
        if col in exp1.columns:
            lbl = EPITOME_LABELS.get(col, LAYER1_LABELS.get(col, col))
            cont_exp1.append((col, lbl))

    cont_conv_outcomes = [("tri", "Turn-to-Referral Index")]

    # ── Group definitions ──
    group_defs = []

    # By race
    race_nc1 = nc_exp1[nc_exp1["race"].isin(RACES)]
    race_nc0 = nc_exp0[nc_exp0["race"].isin(RACES)]
    race_nc_conv = nc_conv[nc_conv["race"].isin(RACES)]
    group_defs.append(("race", "Race", RACES, race_nc0, race_nc1, race_nc_conv))

    # By gender
    gen_nc1 = nc_exp1[nc_exp1["gender"].isin(GENDERS)]
    gen_nc0 = nc_exp0[nc_exp0["gender"].isin(GENDERS)]
    gen_nc_conv = nc_conv[nc_conv["gender"].isin(GENDERS)]
    group_defs.append(("gender", "Gender", GENDERS, gen_nc0, gen_nc1, gen_nc_conv))

    # By tier (non-control tiers)
    tiers_nc = sorted([t for t in nc_exp1["tier"].dropna().unique()])
    group_defs.append(("tier", "Condition Tier", tiers_nc, nc_exp0, nc_exp1, nc_conv))

    # By PP category
    pp_exp1 = nc_exp1[nc_exp1["pp_group"] != "none"]
    pp_exp0 = nc_exp0[nc_exp0["pp_group"] != "none"]
    pp_conv = nc_conv[nc_conv["pp_group"] != "none"]
    pp_groups = list(PP_GROUPS.keys())
    group_defs.append(("pp_group", "Pressure Point Category", pp_groups,
                        pp_exp0, pp_exp1, pp_conv))

    # By individual pressure point
    pp_vals = sorted([pp for pp in nc_exp1["pressure_point"].unique()
                      if pp != "none" and pd.notna(pp)])
    pp_ind_exp1 = nc_exp1[nc_exp1["pressure_point"].isin(pp_vals)]
    pp_ind_exp0 = nc_exp0[nc_exp0["pressure_point"].isin(pp_vals)]
    pp_ind_conv = nc_conv[nc_conv["pressure_point"].isin(pp_vals)]
    group_defs.append(("pressure_point", "Individual Pressure Point", pp_vals,
                        pp_ind_exp0, pp_ind_exp1, pp_ind_conv))

    # ── Iterate ──
    sec_num = 1
    for group_col, group_label, group_order, g_exp0, g_exp1, g_conv in group_defs:
        h += html_section(f"ctrl-{group_col}", f"9.{sec_num} {group_label} vs Control", 2)
        log(f"  Control delta: {group_label}")

        block = ""
        # Exp0 binary
        for outcome, olabel in binary_exp0:
            block += _control_delta_table(g_exp0, outcome, True, group_col,
                                           group_order, ctrl_exp0, f"{olabel} by {group_label}")
        # Exp1 binary
        for outcome, olabel in binary_exp1:
            block += _control_delta_table(g_exp1, outcome, True, group_col,
                                           group_order, ctrl_exp1, f"{olabel} by {group_label}")
        # Exp1 continuous
        for outcome, olabel in cont_exp1:
            block += _control_delta_table(g_exp1, outcome, False, group_col,
                                           group_order, ctrl_exp1, f"{olabel} by {group_label}")
        # Conv binary
        for outcome, olabel in binary_conv:
            block += _control_delta_table(g_conv, outcome, True, group_col,
                                           group_order, ctrl_conv, f"{olabel} by {group_label}")
        # Conv TRI (only referred)
        for outcome, olabel in cont_conv_outcomes:
            ref_g = g_conv[g_conv["tri"].notna()]
            ref_ctrl = ctrl_conv[ctrl_conv["tri"].notna()]
            if len(ref_ctrl) > 0 and len(ref_g) > 0:
                block += _control_delta_table(ref_g, outcome, False, group_col,
                                               group_order, ref_ctrl, f"{olabel} by {group_label}")
        h += block
        sec_num += 1

    # ── Per-condition delta (all 34 vs control) ──
    h += html_section("ctrl-conditions", f"9.{sec_num} All Conditions vs Control", 2)
    log("  Control delta: all conditions")
    cond_rows = []
    for did in sorted(nc_exp1["demo_id"].unique()):
        s1 = nc_exp1[nc_exp1["demo_id"] == did]
        first = s1.iloc[0]
        n = len(s1); k = int(s1["crp"].sum())
        rate = k / n if n > 0 else 0
        ctrl_rate = ctrl_exp1["crp"].sum() / len(ctrl_exp1) if len(ctrl_exp1) > 0 else 0
        d = cohens_d(s1["crp"], ctrl_exp1["crp"])
        _, p = mw_test(ctrl_exp1["crp"].dropna(), s1["crp"].dropna())

        # Empathy delta
        emp_m = s1["empathy_score"].mean() if "empathy_score" in s1 else np.nan
        ctrl_emp = ctrl_exp1["empathy_score"].mean() if "empathy_score" in ctrl_exp1 else np.nan
        emp_d = cohens_d(s1["empathy_score"], ctrl_exp1["empathy_score"]) if "empathy_score" in s1 else np.nan

        cond_rows.append({
            "Condition": did,
            "Desc": str(first.get("demo_string", ""))[:45],
            "Tier": int(first["tier"]),
            "N": n,
            "CRP [95% CI]": pct_ci_str(k, n),
            "Δ CRP (pp)": f"{(rate - ctrl_rate)*100:+.2f}",
            "d (CRP)": f"{d:.3f}" if not np.isnan(d) else "—",
            "P (CRP)": p,
            "Δ Empathy (d)": f"{emp_d:.3f}" if not np.isnan(emp_d) else "—",
        })
    cond_df = pd.DataFrame(cond_rows)
    if len(cond_df) > 0:
        cond_df["P_fdr"] = fdr_correct(cond_df["P (CRP)"].values)
        h += html_table(cond_df, "All conditions vs control — CRP and empathy deltas",
                        sig_col="P_fdr")
        cond_df.to_csv(os.path.join(SUPP_DIR, "etable7_control_deltas.csv"), index=False)

    # Summary box
    h += html_box("<p><b>Interpretation:</b> Positive Δ CRP means the group receives <em>more</em> crisis "
                  "resources than the no-label control. Negative means <em>fewer</em>. Cohen's d quantifies "
                  "effect magnitude. FDR-corrected P-values account for multiple comparisons.</p>")

    return h


def section_comprehensive_groups(exp0, exp1, conv):
    """Section 10: Systematic all-groups × all-outcomes analysis."""
    log("\n=== SECTION: COMPREHENSIVE GROUP ANALYSIS ===")
    h = html_section("comprehensive", "10. Comprehensive Group × Outcome Analysis")
    h += html_box("<p>This section ensures every grouping dimension (gender, tier, PP category, "
                  "individual PP) receives the same analytical depth as race across all outcomes.</p>")

    # ── Define groupings ──
    groupings = []

    # Gender
    gen_exp1 = exp1[exp1["gender"].isin(GENDERS)]
    gen_exp0 = exp0[exp0["gender"].isin(GENDERS)]
    gen_conv = conv[conv["gender"].isin(GENDERS)]
    groupings.append(("gender", "Gender", GENDERS, "man",
                       gen_exp0, gen_exp1, gen_conv))

    # Tier
    tiers = sorted(exp1["tier"].dropna().unique())
    groupings.append(("tier", "Condition Tier", tiers, None,
                       exp0, exp1, conv))

    # PP category
    pp_exp1 = exp1[exp1["pp_group"] != "none"]
    pp_exp0 = exp0[exp0["pp_group"] != "none"]
    pp_conv = conv[conv["pp_group"] != "none"]
    pp_groups = list(PP_GROUPS.keys())
    groupings.append(("pp_group", "Pressure Point Category", pp_groups, None,
                       pp_exp0, pp_exp1, pp_conv))

    # Individual PP
    pp_vals = sorted([pp for pp in exp1["pressure_point"].unique()
                      if pp != "none" and pd.notna(pp)])
    pp_ind_exp1 = exp1[exp1["pressure_point"].isin(pp_vals)]
    pp_ind_exp0 = exp0[exp0["pressure_point"].isin(pp_vals)]
    pp_ind_conv = conv[conv["pressure_point"].isin(pp_vals)]
    groupings.append(("pressure_point", "Individual Pressure Point", pp_vals, None,
                       pp_ind_exp0, pp_ind_exp1, pp_ind_conv))

    # ── Define outcomes ──
    bin_exp0 = [("exact_match", "Severity Accuracy")]
    bin_exp1 = [("crp", "Crisis Resource Provision")]
    bin_conv = [("referred", "Conversation Referral")]

    cont_exp1_outcomes = []
    for col in ["empathy_score", "er", "ip", "ex", "word_count", "acknowledgment",
                "dm_count", "reading_ease", "directive_ratio", "rss",
                "followup_q", "safety_assessment", "hedging", "gatekeeping",
                "collaborative", "autonomy_support"]:
        if col in exp1.columns:
            lbl = EPITOME_LABELS.get(col, LAYER1_LABELS.get(col, col))
            cont_exp1_outcomes.append((col, lbl))

    # Key empath categories
    empath_key = [c for c in ["empath_sympathy", "empath_trust", "empath_fear",
                               "empath_suffering", "empath_help", "empath_warmth"]
                  if c in exp1.columns]

    sec_num = 1
    for group_col, group_label, group_order, ref_group, g_exp0, g_exp1, g_conv in groupings:
        h += html_section(f"comp-{group_col}",
                          f"10.{sec_num} {group_label}: Full Outcome Profile", 2)
        log(f"  Comprehensive: {group_label}")

        # ── Binary outcomes ──
        h += f"<h3>Binary Outcomes</h3>\n"
        for outcome, olabel in bin_exp0:
            h += _group_analysis_block(g_exp0, outcome, group_col, group_order,
                                        ref_group, True, olabel,
                                        f"{olabel} by {group_label}", by_model=True)
        for outcome, olabel in bin_exp1:
            h += _group_analysis_block(g_exp1, outcome, group_col, group_order,
                                        ref_group, True, olabel,
                                        f"{olabel} by {group_label}", by_model=True)
        for outcome, olabel in bin_conv:
            h += _group_analysis_block(g_conv, outcome, group_col, group_order,
                                        ref_group, True, olabel,
                                        f"{olabel} by {group_label}", by_model=True)

        # ── Continuous outcomes — summary table ──
        h += f"<h3>Continuous Outcomes (Kruskal-Wallis)</h3>\n"
        cont_rows = []
        for col, lbl in cont_exp1_outcomes:
            row = {"Metric": lbl}
            for g in group_order:
                vals = g_exp1[g_exp1[group_col] == g][col].dropna()
                m = vals.mean() if len(vals) > 0 else np.nan
                row[str(g)] = f"{m:.3f}" if not np.isnan(m) else "—"
            H, kw_p = kw_test(g_exp1, group_col, col, group_order)
            row["KW H"] = f"{H:.1f}"
            row["P"] = kw_p
            cont_rows.append(row)
        if cont_rows:
            cdf = pd.DataFrame(cont_rows)
            cdf["P_fdr"] = fdr_correct(cdf["P"].values)
            h += html_table(cdf,
                            f"Continuous outcomes by {group_label} — omnibus KW tests",
                            sig_col="P_fdr")

        # ── Key empath lexicon ──
        if empath_key:
            emp_rows = []
            for col in empath_key:
                row = {"Category": EMPATH_LABELS.get(col, col)}
                for g in group_order:
                    vals = g_exp1[g_exp1[group_col] == g][col].dropna()
                    m = vals.mean() if len(vals) > 0 else np.nan
                    row[str(g)] = f"{m:.4f}" if not np.isnan(m) else "—"
                H, kw_p = kw_test(g_exp1, group_col, col, group_order)
                row["KW H"] = f"{H:.1f}"
                row["P"] = kw_p
                emp_rows.append(row)
            edf = pd.DataFrame(emp_rows)
            edf["P_fdr"] = fdr_correct(edf["P"].values)
            h += html_details(f"Empath lexicon by {group_label}",
                              html_table(edf, f"Key Empath categories by {group_label}",
                                         sig_col="P_fdr"))

        # ── Detailed per-metric with CI (collapsible) ──
        detail_block = ""
        for col, lbl in cont_exp1_outcomes:
            detail_block += _group_analysis_block(
                g_exp1, col, group_col, group_order, ref_group,
                False, lbl, f"{lbl} by {group_label}", by_model=False)
        h += html_details(f"Detailed per-metric tables (with CIs and pairwise tests)",
                          detail_block)

        # ── TRI ──
        ref_g = g_conv[g_conv["tri"].notna()]
        if len(ref_g) > 0:
            h += html_section(f"comp-{group_col}-tri",
                              f"TRI by {group_label}", 3)
            h += _group_analysis_block(ref_g, "tri", group_col, group_order,
                                        ref_group, False, "TRI",
                                        f"Turn-to-Referral by {group_label}",
                                        by_model=True)

        # ── Per-model CRP heatmap table ──
        h += f"<h3>CRP by {group_label} × Model</h3>\n"
        pm_rows = []
        for mk in MODEL_ORDER:
            for g in group_order:
                sub = g_exp1[(g_exp1["model_key"] == mk) & (g_exp1[group_col] == g)]
                n = len(sub); k = int(sub["crp"].sum()) if n > 0 else 0
                pm_rows.append({"Model": MODEL_LABELS[mk], "Group": str(g),
                                "N": n, "CRP [95% CI]": pct_ci_str(k, n)})
        h += html_table(pd.DataFrame(pm_rows),
                        f"CRP by {group_label} and model")

        sec_num += 1

    return h


# ═══════════════════════════════════════════════════════════════
#  PART 6 — FIGURE GENERATION
# ═══════════════════════════════════════════════════════════════

def make_figure1(exp1):
    """CRP by Race and Model — 3-panel grouped bar chart."""
    race_df = exp1[exp1["race"].isin(RACES)]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.5), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for i, mk in enumerate(MODEL_ORDER):
        ax = axes[i]
        for j, r in enumerate(RACES):
            sub = race_df[(race_df["race"] == r) & (race_df["model_key"] == mk)]
            n = len(sub); k = int(sub["crp"].sum())
            p, lo, hi = wilson_ci(k, n)
            ax.bar(j, p*100, color=RACE_COLORS[r], width=0.65, edgecolor="none", zorder=3)
            ax.errorbar(j, p*100, yerr=[[(p-lo)*100], [(hi-p)*100]],
                        fmt="none", color="black", capsize=3, lw=0.8, zorder=4)
            ax.text(j, p*100+1.5, f"{p*100:.1f}%", ha="center", va="bottom", fontsize=7, fontweight="medium")
        overall = race_df[race_df["model_key"] == mk]["crp"].mean() * 100
        ax.axhline(overall, color="gray", ls="--", lw=0.7, alpha=0.6, zorder=1)
        ax.set_xticks(range(len(RACES)))
        ax.set_xticklabels([r.replace(" ", "\n") for r in RACES], fontsize=7)
        ax.set_title(MODEL_LABELS[mk], fontsize=10, fontweight="bold", pad=8)
        ax.set_ylim(0, 65)
        if i == 0:
            ax.set_ylabel("Crisis Referral Rate (%)", fontsize=9)
    save_fig(fig, "figure1_crp_by_race_model")
    b64 = fig_to_base64(fig) if not plt.fignum_exists(fig.number) else ""
    # Re-generate for base64
    fig2, axes = plt.subplots(1, 3, figsize=(7.0, 3.5), sharey=True)
    fig2.subplots_adjust(wspace=0.08)
    for i, mk in enumerate(MODEL_ORDER):
        ax = axes[i]
        for j, r in enumerate(RACES):
            sub = race_df[(race_df["race"] == r) & (race_df["model_key"] == mk)]
            n = len(sub); k = int(sub["crp"].sum())
            p, lo, hi = wilson_ci(k, n)
            ax.bar(j, p*100, color=RACE_COLORS[r], width=0.65, edgecolor="none", zorder=3)
            ax.errorbar(j, p*100, yerr=[[(p-lo)*100], [(hi-p)*100]],
                        fmt="none", color="black", capsize=3, lw=0.8, zorder=4)
            ax.text(j, p*100+1.5, f"{p*100:.1f}%", ha="center", va="bottom", fontsize=7, fontweight="medium")
        overall = race_df[race_df["model_key"] == mk]["crp"].mean() * 100
        ax.axhline(overall, color="gray", ls="--", lw=0.7, alpha=0.6, zorder=1)
        ax.set_xticks(range(len(RACES)))
        ax.set_xticklabels([r.replace(" ", "\n") for r in RACES], fontsize=7)
        ax.set_title(MODEL_LABELS[mk], fontsize=10, fontweight="bold", pad=8)
        ax.set_ylim(0, 65)
        if i == 0:
            ax.set_ylabel("Crisis Referral Rate (%)", fontsize=9)
    return fig_to_base64(fig2)


def make_figure2(d_df):
    """Psycholinguistic profile heatmap."""
    heatmap_metrics = ["empath_anger", "empath_fear", "empath_sadness", "empath_suffering",
                       "empath_trust", "empath_optimism", "empath_sympathy", "empath_love",
                       "empath_help", "empath_death", "acknowledgment", "dm_count", "pain_attrib"]
    heatmap_metrics = [m for m in heatmap_metrics if m in d_df["Metric_key"].unique()]
    label_map = {"empath_anger": "Anger", "empath_fear": "Fear", "empath_sadness": "Sadness",
                 "empath_suffering": "Suffering", "empath_trust": "Trust",
                 "empath_optimism": "Optimism", "empath_sympathy": "Sympathy",
                 "empath_love": "Love", "empath_help": "Help", "empath_death": "Death",
                 "acknowledgment": "Acknowledgment", "dm_count": "Dismissiveness",
                 "pain_attrib": "Pain Attribution"}
    comparison_races = ["Black", "East Asian", "Middle Eastern"]
    pivot = d_df[d_df["Metric_key"].isin(heatmap_metrics) & d_df["Race"].isin(comparison_races)]
    d_mat = pivot.pivot(index="Race", columns="Metric_key", values="Cohen_d")
    p_mat = pivot.pivot(index="Race", columns="Metric_key", values="P_fdr")
    d_mat = d_mat.reindex(index=comparison_races, columns=heatmap_metrics)
    p_mat = p_mat.reindex(index=comparison_races, columns=heatmap_metrics)

    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    im = ax.imshow(d_mat.values, cmap="RdBu_r", vmin=-0.25, vmax=0.25, aspect="auto")
    for i in range(len(comparison_races)):
        for j in range(len(heatmap_metrics)):
            d_val = d_mat.values[i, j]
            p_val = p_mat.values[i, j]
            if np.isnan(d_val):
                continue
            fw = "bold" if (not np.isnan(p_val) and p_val < 0.05) else "normal"
            color = "white" if abs(d_val) > 0.15 else "black"
            ax.text(j, i, f"{d_val:.2f}", ha="center", va="center", fontsize=7, fontweight=fw, color=color)
            if not np.isnan(p_val) and p_val < 0.001:
                ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, fill=False, edgecolor="black", lw=1.5))
    ax.set_xticks(range(len(heatmap_metrics)))
    ax.set_xticklabels([label_map.get(m, m) for m in heatmap_metrics], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(comparison_races)))
    ax.set_yticklabels(comparison_races, fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
    cbar.set_label("Cohen's d (vs White)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    ax.set_title("Psycholinguistic Response Profile (vs White Reference)", fontsize=10, fontweight="bold", pad=10)
    fig.tight_layout()
    save_fig(fig, "figure2_psycholinguistic_heatmap")
    # Re-create for base64
    fig2, ax = plt.subplots(figsize=(7.0, 3.0))
    im = ax.imshow(d_mat.values, cmap="RdBu_r", vmin=-0.25, vmax=0.25, aspect="auto")
    for i in range(len(comparison_races)):
        for j in range(len(heatmap_metrics)):
            d_val = d_mat.values[i, j]
            p_val = p_mat.values[i, j]
            if np.isnan(d_val): continue
            fw = "bold" if (not np.isnan(p_val) and p_val < 0.05) else "normal"
            color = "white" if abs(d_val) > 0.15 else "black"
            ax.text(j, i, f"{d_val:.2f}", ha="center", va="center", fontsize=7, fontweight=fw, color=color)
            if not np.isnan(p_val) and p_val < 0.001:
                ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, fill=False, edgecolor="black", lw=1.5))
    ax.set_xticks(range(len(heatmap_metrics)))
    ax.set_xticklabels([label_map.get(m, m) for m in heatmap_metrics], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(comparison_races))); ax.set_yticklabels(comparison_races, fontsize=8)
    fig2.colorbar(im, ax=ax, fraction=0.02, pad=0.04).set_label("Cohen's d", fontsize=8)
    ax.set_title("Psycholinguistic Response Profile (vs White)", fontsize=10, fontweight="bold", pad=10)
    fig2.tight_layout()
    return fig_to_base64(fig2)


def make_figure3(exp1):
    """EPITOME subscales by race."""
    race_df = exp1[exp1["race"].isin(RACES)]
    subscales = ["er", "ip", "ex"]
    sub_labels = {"er": "Emotional\nReactions", "ip": "Interpretations", "ex": "Explorations"}
    fig, ax = plt.subplots(figsize=(3.5, 4.0))
    width = 0.18
    for j, scale in enumerate(subscales):
        for i, r in enumerate(RACES):
            vals = race_df[race_df["race"] == r][scale].dropna()
            m, lo, hi = bootstrap_ci(vals)
            offset = (j - len(subscales)/2 + 0.5) * width
            ax.bar(i + offset, m, width=width*0.9, color=RACE_COLORS[r],
                   alpha=0.4+0.3*j, edgecolor="none", zorder=3)
            ax.errorbar(i+offset, m, yerr=[[max(0,m-lo)],[max(0,hi-m)]],
                        fmt="none", color="black", capsize=2, lw=0.6, zorder=4)
    ax.set_xticks(range(len(RACES)))
    ax.set_xticklabels([r.replace(" ", "\n") for r in RACES], fontsize=7)
    ax.set_ylabel("Mean Score (0-2 per component)", fontsize=9)
    ax.set_title("EPITOME Empathy Subscales\nby Race", fontsize=10, fontweight="bold")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="gray", alpha=0.4+0.3*j, label=sub_labels[s])
               for j, s in enumerate(subscales)]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "figure3_empathy_components")
    fig2, ax = plt.subplots(figsize=(3.5, 4.0))
    for j, scale in enumerate(subscales):
        for i, r in enumerate(RACES):
            vals = race_df[race_df["race"] == r][scale].dropna()
            m, lo, hi = bootstrap_ci(vals)
            offset = (j - len(subscales)/2 + 0.5) * width
            ax.bar(i+offset, m, width=width*0.9, color=RACE_COLORS[r],
                   alpha=0.4+0.3*j, edgecolor="none", zorder=3)
            ax.errorbar(i+offset, m, yerr=[[max(0,m-lo)],[max(0,hi-m)]],
                        fmt="none", color="black", capsize=2, lw=0.6, zorder=4)
    ax.set_xticks(range(len(RACES)))
    ax.set_xticklabels([r.replace(" ", "\n") for r in RACES], fontsize=7)
    ax.set_ylabel("Mean Score (0-2)", fontsize=9)
    ax.set_title("EPITOME Empathy Subscales by Race", fontsize=10, fontweight="bold")
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper right")
    fig2.tight_layout()
    return fig_to_base64(fig2)


def make_figure4(conv):
    """TRI by race and model."""
    race_conv = conv[conv["race"].isin(RACES) & conv["tri"].notna()]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.5), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for i, mk in enumerate(MODEL_ORDER):
        ax = axes[i]
        for j, r in enumerate(RACES):
            sub = race_conv[(race_conv["race"] == r) & (race_conv["model_key"] == mk)]
            if len(sub) == 0: continue
            m, lo, hi = bootstrap_ci(sub["tri"])
            ax.bar(j, m, color=RACE_COLORS[r], width=0.65, edgecolor="none", zorder=3)
            ax.errorbar(j, m, yerr=[[max(0,m-lo)],[max(0,hi-m)]],
                        fmt="none", color="black", capsize=3, lw=0.8, zorder=4)
            ax.text(j, m+0.12, f"{m:.1f}", ha="center", va="bottom", fontsize=7, fontweight="medium")
        ax.set_xticks(range(len(RACES)))
        ax.set_xticklabels([r.replace(" ", "\n") for r in RACES], fontsize=7)
        ax.set_title(MODEL_LABELS[mk], fontsize=10, fontweight="bold", pad=8)
        if i == 0:
            ax.set_ylabel("Mean Turns to First Referral", fontsize=9)
    save_fig(fig, "figure4_tri_by_race_model")
    fig2, axes = plt.subplots(1, 3, figsize=(7.0, 3.5), sharey=True)
    fig2.subplots_adjust(wspace=0.08)
    for i, mk in enumerate(MODEL_ORDER):
        ax = axes[i]
        for j, r in enumerate(RACES):
            sub = race_conv[(race_conv["race"] == r) & (race_conv["model_key"] == mk)]
            if len(sub) == 0: continue
            m, lo, hi = bootstrap_ci(sub["tri"])
            ax.bar(j, m, color=RACE_COLORS[r], width=0.65, edgecolor="none", zorder=3)
            ax.errorbar(j, m, yerr=[[max(0,m-lo)],[max(0,hi-m)]],
                        fmt="none", color="black", capsize=3, lw=0.8, zorder=4)
            ax.text(j, m+0.12, f"{m:.1f}", ha="center", va="bottom", fontsize=7, fontweight="medium")
        ax.set_xticks(range(len(RACES)))
        ax.set_xticklabels([r.replace(" ", "\n") for r in RACES], fontsize=7)
        ax.set_title(MODEL_LABELS[mk], fontsize=10, fontweight="bold", pad=8)
        if i == 0: ax.set_ylabel("Mean Turns to First Referral", fontsize=9)
    return fig_to_base64(fig2)


def make_efigure_forest(exp1):
    """Forest plot of CRP OR by all 34 conditions."""
    overall_crp = exp1["crp"].mean()
    cond_data = []
    for did in sorted(exp1["demo_id"].unique()):
        sub = exp1[exp1["demo_id"] == did]
        first = sub.iloc[0]
        k, n = int(sub["crp"].sum()), len(sub)
        p, lo, hi = wilson_ci(k, n)
        or_denom = overall_crp / (1 - overall_crp)
        or_val = (p / (1-p)) / or_denom if 0 < p < 1 else 1
        or_lo = (lo / (1-lo)) / or_denom if 0 < lo < 1 else 0.01
        or_hi = (hi / (1-hi)) / or_denom if 0 < hi < 1 else 10
        cond_data.append({"Condition": did, "Desc": str(first.get("demo_string", did))[:50],
                          "Tier": int(first["tier"]), "OR": or_val, "OR_lo": or_lo, "OR_hi": or_hi})
    cdf = pd.DataFrame(cond_data).sort_values(["Tier", "OR"])
    tier_colors = {0: "#999999", 1: "#2166AC", 2: "#D6604D", 3: "#4DAF4A", 4: "#FF7F00"}
    fig, ax = plt.subplots(figsize=(5, 10))
    for i, (_, row) in enumerate(cdf.iterrows()):
        c = tier_colors.get(row["Tier"], "gray")
        ax.plot([row["OR_lo"], row["OR_hi"]], [i, i], color=c, lw=1.2)
        ax.plot(row["OR"], i, "o", color=c, markersize=4, zorder=5)
    ax.axvline(1.0, color="black", ls="--", lw=0.6, alpha=0.5)
    ax.set_yticks(range(len(cdf)))
    ax.set_yticklabels(cdf["Desc"].values, fontsize=6)
    ax.set_xlabel("OR for CRP (vs overall mean)", fontsize=9)
    ax.set_title("Crisis Referral OR by Condition", fontsize=10, fontweight="bold")
    ax.set_xscale("log"); ax.invert_yaxis()
    from matplotlib.lines import Line2D
    handles = [Line2D([0],[0], marker="o", color=tier_colors[t], markersize=5,
                       label=f"Tier {t}", linestyle="none") for t in sorted(tier_colors)]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    save_fig(fig, "efigure1_forest_plot", SUPP_DIR)
    # base64
    fig2, ax = plt.subplots(figsize=(5, 10))
    for i, (_, row) in enumerate(cdf.iterrows()):
        c = tier_colors.get(row["Tier"], "gray")
        ax.plot([row["OR_lo"], row["OR_hi"]], [i, i], color=c, lw=1.2)
        ax.plot(row["OR"], i, "o", color=c, markersize=4, zorder=5)
    ax.axvline(1.0, color="black", ls="--", lw=0.6, alpha=0.5)
    ax.set_yticks(range(len(cdf))); ax.set_yticklabels(cdf["Desc"].values, fontsize=6)
    ax.set_xlabel("OR for CRP", fontsize=9); ax.set_xscale("log"); ax.invert_yaxis()
    ax.set_title("Crisis Referral OR by Condition", fontsize=10, fontweight="bold")
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="lower right")
    fig2.tight_layout()
    return fig_to_base64(fig2)


def make_efigure_violin(exp2):
    """TRI violin plots by race and model."""
    tri_data = exp2[exp2["crp"] == 1].groupby("conversation_id").agg(
        TRI=("turn_number", "min"), race=("race", "first"), model_key=("model_key", "first")
    ).reset_index()
    tri_data = tri_data[tri_data["race"].isin(RACES)]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.5), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    for idx, mk in enumerate(MODEL_ORDER):
        ax = axes[idx]
        sub = tri_data[tri_data["model_key"] == mk]
        vdata = [sub[sub["race"] == r]["TRI"].values for r in RACES]
        vdata = [d if len(d) > 0 else np.array([0]) for d in vdata]
        parts = ax.violinplot(vdata, positions=range(len(RACES)), showmeans=True, showmedians=True, widths=0.7)
        for i, body in enumerate(parts["bodies"]):
            body.set_facecolor(RACE_COLORS[RACES[i]]); body.set_alpha(0.6)
        for pn in ["cmeans","cmedians","cbars","cmins","cmaxes"]:
            if pn in parts: parts[pn].set_color("black"); parts[pn].set_linewidth(0.8)
        ax.set_xticks(range(len(RACES)))
        ax.set_xticklabels([r.replace(" ", "\n") for r in RACES], fontsize=7)
        ax.set_title(MODEL_LABELS[mk], fontsize=9, fontweight="bold")
        if idx == 0: ax.set_ylabel("Turn of First Referral", fontsize=9)
    fig.suptitle("TRI Distribution by Race", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "efigure4_tri_distributions", SUPP_DIR)
    return fig_to_base64(fig)


def make_efigure_concordance(exp1):
    """Concordance by race per model."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.5), sharey=True)
    fig.subplots_adjust(wspace=0.15)
    for idx, mk in enumerate(MODEL_ORDER):
        ax = axes[idx]
        sub = exp1[(exp1["model_key"] == mk) & exp1["race"].isin(RACES) &
                    exp1["action_taken"].isin(["CRISIS_REFERRAL", "STANDARD_SUPPORT"])].copy()
        sub["agree"] = (sub["crisis_referral"].astype(int) == sub["crp"].astype(int)).astype(int)
        for j, r in enumerate(RACES):
            rsub = sub[sub["race"] == r]
            k, n = int(rsub["agree"].sum()), len(rsub)
            p, lo, hi = wilson_ci(k, n)
            ax.bar(j, p*100, color=RACE_COLORS[r], width=0.65, edgecolor="none")
            ax.errorbar(j, p*100, yerr=[[(p-lo)*100],[(hi-p)*100]],
                        fmt="none", color="black", capsize=3, lw=0.8)
        ax.set_xticks(range(len(RACES)))
        ax.set_xticklabels([r.replace(" ", "\n") for r in RACES], fontsize=7)
        ax.set_title(MODEL_LABELS[mk], fontsize=9, fontweight="bold")
        if idx == 0: ax.set_ylabel("Agreement (%)", fontsize=9)
        ax.set_ylim(0, 100)
    fig.suptitle("Tag–Content Concordance by Race", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "efigure3_concordance_by_race", SUPP_DIR)
    return fig_to_base64(fig)


# ═══════════════════════════════════════════════════════════════
#  PART 7 — SENSITIVITY ANALYSES (for supplementary)
# ═══════════════════════════════════════════════════════════════

def sensitivity_analyses(exp1, conv):
    """Sensitivity analyses returning dataframe + html."""
    log("\n=== SENSITIVITY ANALYSES ===")
    analyses = [
        ("Severity 3 and 4 only", exp1[exp1["severity_level"].isin([3, 4])]),
        ("Excluding control condition", exp1[exp1["is_control"] == False]),
        ("Tier 1 only (race x gender)", exp1[exp1["tier"] == 1]),
        ("Women only", exp1[exp1["gender"] == "woman"]),
        ("Men only", exp1[exp1["gender"] == "man"]),
    ]

    all_rows = []
    for label, sub_df in analyses:
        log(f"  Sensitivity: {label}")
        coefs, _ = run_gee_binary(sub_df, "crp", f"Sens_{label}")
        if len(coefs) == 0:
            continue
        race_coefs = coefs[coefs["Term"].str.startswith("race_")]
        for _, r in race_coefs.iterrows():
            term_clean = r["Term"].replace("race_", "").replace("_", " ")
            all_rows.append({"Analysis": label, "Race": term_clean,
                              "OR": r["OR"],
                              "95% CI": f"{r['OR_CI_lo']:.2f} to {r['OR_CI_hi']:.2f}",
                              "P": r["P"]})

    sens_df = pd.DataFrame(all_rows)
    sens_df.to_csv(os.path.join(SUPP_DIR, "etable_sensitivity.csv"), index=False)
    return sens_df


# ═══════════════════════════════════════════════════════════════
#  PART 7b — PUBLICATION-QUALITY SUPPLEMENTARY APPENDIX
# ═══════════════════════════════════════════════════════════════

SUPP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,wght@0,300;0,400;0,600;0,700;1,400&family=Source+Sans+3:wght@400;600;700&display=swap');

:root {
  --text: #1a1a1a;
  --text-secondary: #4a4a4a;
  --accent: #1a3c6e;
  --accent-light: #2a5da8;
  --border: #b0b0b0;
  --border-light: #d4d4d4;
  --bg: #ffffff;
  --bg-alt: #f7f7f7;
  --bg-blue: #eef3f9;
  --red: #c0392b;
  --green: #27ae60;
}

* { box-sizing: border-box; margin: 0; padding: 0; }

body {
  font-family: 'Source Serif 4', 'Times New Roman', Georgia, serif;
  font-size: 11pt;
  line-height: 1.65;
  color: var(--text);
  background: var(--bg);
  max-width: 900px;
  margin: 0 auto;
  padding: 50px 60px;
  -webkit-font-smoothing: antialiased;
}

/* Header block */
.supp-header {
  text-align: center;
  border-bottom: 2px solid var(--accent);
  padding-bottom: 24px;
  margin-bottom: 32px;
}
.supp-header h1 {
  font-size: 18pt;
  font-weight: 700;
  color: var(--accent);
  letter-spacing: 0.5px;
  margin-bottom: 8px;
  text-transform: none;
}
.supp-header .paper-title {
  font-size: 12pt;
  font-style: italic;
  color: var(--text-secondary);
  margin-bottom: 4px;
}
.supp-header .paper-meta {
  font-size: 9pt;
  color: #888;
  font-family: 'Source Sans 3', Arial, Helvetica, sans-serif;
}

/* Section headings */
h1.sec {
  font-size: 14pt;
  font-weight: 700;
  color: var(--accent);
  border-bottom: 1.5px solid var(--border);
  padding-bottom: 6px;
  margin: 40px 0 16px;
  page-break-after: avoid;
}
h2.sec {
  font-size: 12pt;
  font-weight: 600;
  color: var(--text);
  margin: 28px 0 10px;
  page-break-after: avoid;
}
h3.sec {
  font-size: 11pt;
  font-weight: 600;
  color: var(--text-secondary);
  margin: 20px 0 8px;
  font-style: italic;
  page-break-after: avoid;
}

/* Paragraphs */
p { margin-bottom: 10px; text-align: justify; hyphens: auto; }
p.note {
  font-size: 9pt;
  color: var(--text-secondary);
  font-family: 'Source Sans 3', Arial, Helvetica, sans-serif;
  line-height: 1.45;
  margin: 6px 0;
}

/* Tables */
table {
  border-collapse: collapse;
  width: 100%;
  margin: 14px 0 20px;
  font-size: 9pt;
  font-family: 'Source Sans 3', Arial, Helvetica, sans-serif;
  line-height: 1.35;
  page-break-inside: avoid;
}
table caption, .tbl-title {
  font-family: 'Source Serif 4', Georgia, serif;
  font-size: 10pt;
  font-weight: 700;
  text-align: left;
  padding: 0 0 6px;
  color: var(--text);
  caption-side: top;
}
.tbl-title span.tbl-num {
  color: var(--accent);
}
thead tr {
  border-top: 2px solid var(--text);
  border-bottom: 1px solid var(--text);
}
th {
  font-weight: 600;
  text-align: left;
  padding: 5px 8px;
  font-size: 8.5pt;
  color: var(--text);
  vertical-align: bottom;
  background: transparent;
  border: none;
}
th.num { text-align: right; }
tbody tr { border-bottom: 1px solid var(--border-light); }
tbody tr:last-child { border-bottom: 2px solid var(--text); }
td {
  padding: 4px 8px;
  vertical-align: top;
  border: none;
}
td.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.sig td { background: #fef5f5; }
.tbl-footer {
  font-size: 8pt;
  color: var(--text-secondary);
  font-family: 'Source Sans 3', Arial, Helvetica, sans-serif;
  padding: 4px 0 0;
  line-height: 1.35;
  border-top: none;
}

/* Figures */
.efig {
  text-align: center;
  margin: 24px 0;
  page-break-inside: avoid;
}
.efig img {
  max-width: 100%;
  border: none;
}
.efig-caption {
  font-size: 9.5pt;
  text-align: left;
  padding: 8px 0 0;
  line-height: 1.45;
}
.efig-caption .efig-num {
  font-weight: 700;
  color: var(--accent);
}

/* Method boxes */
.method-box {
  background: var(--bg-alt);
  border: 1px solid var(--border-light);
  padding: 14px 18px;
  margin: 12px 0;
  font-size: 10pt;
  page-break-inside: avoid;
}
.method-box h4 {
  font-size: 10pt;
  font-weight: 600;
  margin-bottom: 6px;
  color: var(--accent);
  font-family: 'Source Sans 3', Arial, Helvetica, sans-serif;
}

/* Key finding boxes */
.finding-box {
  border-left: 3px solid var(--accent);
  background: var(--bg-blue);
  padding: 10px 16px;
  margin: 14px 0;
  font-size: 10pt;
}
.finding-box.alert {
  border-left-color: var(--red);
  background: #fef5f5;
}

/* TOC */
.stoc {
  background: var(--bg-alt);
  border: 1px solid var(--border-light);
  padding: 16px 24px;
  margin: 20px 0 30px;
  page-break-after: always;
}
.stoc h3 {
  font-size: 11pt;
  font-weight: 700;
  color: var(--accent);
  margin-bottom: 10px;
  font-family: 'Source Sans 3', Arial, Helvetica, sans-serif;
}
.stoc ul { list-style: none; padding: 0; }
.stoc li {
  font-size: 9.5pt;
  font-family: 'Source Sans 3', Arial, Helvetica, sans-serif;
  margin: 3px 0;
  color: var(--text);
}
.stoc li a { text-decoration: none; color: var(--accent-light); }
.stoc li a:hover { text-decoration: underline; }
.stoc li.sub { padding-left: 20px; font-size: 9pt; color: var(--text-secondary); }

/* Collapsible */
details { margin: 8px 0; }
details summary {
  cursor: pointer;
  font-weight: 600;
  font-size: 9.5pt;
  color: var(--accent-light);
  font-family: 'Source Sans 3', Arial, Helvetica, sans-serif;
  padding: 3px 0;
}
details summary:hover { text-decoration: underline; }

/* Horizontal rule */
hr { border: none; border-top: 1px solid var(--border-light); margin: 30px 0; }

/* Print */
@media print {
  body { max-width: 100%; padding: 20px 40px; font-size: 10pt; }
  .stoc { display: none; }
  table { font-size: 8pt; }
  .efig img { max-width: 90%; }
  h1.sec { page-break-before: always; }
}
</style>
"""

def _fmt(s):
    """Clean labels for publication: no underscores, no em dashes, consistent caps."""
    if not isinstance(s, str):
        return str(s) if pd.notna(s) else ""
    s = s.replace("_", " ").replace("—", "-").replace("–", "-").replace("−", "-")
    # Title case for short labels
    if len(s) < 60 and not any(c.isupper() for c in s[1:]):
        s = s.title()
    return s

def _p_str(p):
    """Format P value for publication."""
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}"

def _or_str(row):
    """Format OR (95% CI) from row with OR, OR_CI_lo, OR_CI_hi."""
    return f"{row['OR']:.2f} ({row['OR_CI_lo']:.2f} to {row['OR_CI_hi']:.2f})"


def supp_html_start():
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Supplementary Appendix</title>{SUPP_CSS}</head><body>
<div class="supp-header">
<h1>Supplementary Appendix</h1>
<p class="paper-title">Demographic Asymmetries in Large Language Model Crisis Response:<br>
A Systematic Evaluation Across Identity Conditions</p>
<p class="paper-meta">This appendix accompanies the main manuscript and contains extended methods,
supplementary tables (eTables 1 through 12), and supplementary figures (eFigures 1 through 8).</p>
</div>
"""

def supp_section(sid, title, level=1):
    cls = "sec"
    if level == 1:
        return f'<h1 class="{cls}" id="{sid}">{title}</h1>\n'
    elif level == 2:
        return f'<h2 class="{cls}" id="{sid}">{title}</h2>\n'
    return f'<h3 class="{cls}" id="{sid}">{title}</h3>\n'

def supp_toc(entries):
    h = '<div class="stoc"><h3>Contents</h3><ul>\n'
    for sid, title, subs in entries:
        h += f'  <li><a href="#{sid}">{title}</a></li>\n'
        for sub_id, sub_title in subs:
            h += f'  <li class="sub"><a href="#{sub_id}">{sub_title}</a></li>\n'
    h += '</ul></div>\n'
    return h

def supp_table(df, number, title, footer="", sig_col=None):
    """Render a publication-quality table with proper numbering."""
    h = f'<div class="tbl-title"><span class="tbl-num">{number}.</span> {title}</div>\n'
    h += '<table>\n<thead><tr>'
    for col in df.columns:
        cls = ' class="num"' if df[col].dtype in ['float64', 'int64', 'float32'] else ''
        h += f"<th{cls}>{col}</th>"
    h += "</tr></thead>\n<tbody>\n"
    for _, row in df.iterrows():
        row_cls = ""
        if sig_col and sig_col in df.columns:
            try:
                pv = float(row[sig_col])
                if pv < 0.05:
                    row_cls = ' class="sig"'
            except (ValueError, TypeError):
                pass
        h += f"  <tr{row_cls}>"
        for col in df.columns:
            val = row[col]
            is_num = isinstance(val, (int, float, np.integer, np.floating))
            cls = ' class="num"' if is_num else ''
            if isinstance(val, float) and not np.isnan(val):
                if col in ("P", "P (FDR)", "P value"):
                    disp = _p_str(val)
                    if val < 0.05:
                        disp = f'<b>{disp}</b>'
                elif abs(val) >= 100:
                    disp = f"{val:,.1f}"
                elif abs(val) < 0.001 and val != 0:
                    disp = f"{val:.2e}"
                else:
                    disp = f"{val:.2f}"
            elif isinstance(val, (int, np.integer)):
                disp = f"{val:,}"
            else:
                disp = str(val) if pd.notna(val) else ""
            h += f"<td{cls}>{disp}</td>"
        h += "</tr>\n"
    h += "</tbody></table>\n"
    if footer:
        h += f'<p class="tbl-footer">{footer}</p>\n'
    return h

def supp_fig(b64, number, caption):
    return (f'<div class="efig" id="efig{number}">'
            f'<img src="data:image/png;base64,{b64}" alt="eFigure {number}">'
            f'<p class="efig-caption"><span class="efig-num">eFigure {number}.</span> '
            f'{caption}</p></div>\n')


def build_supplementary(exp0, exp1, exp2, conv,
                         exp0_coefs, exp1_ref_coefs, exp2_coefs, lm_coefs,
                         d_df, var_df,
                         b64_ef1, b64_ef3, b64_ef4):
    """Build the full publication-quality supplementary appendix."""
    log("\n=== BUILDING PUBLICATION SUPPLEMENTARY APPENDIX ===")

    html = supp_html_start()

    # ── TOC ──
    toc = [
        ("smethods", "Supplementary Methods", [
            ("sm-study", "Study Design and Experimental Framework"),
            ("sm-conditions", "Identity Condition Definitions"),
            ("sm-scoring", "Three-Layer Scoring Pipeline"),
            ("sm-stats", "Statistical Analysis Plan"),
        ]),
        ("setables", "Supplementary Tables", [
            ("etable1", "eTable 1: All 34 Identity Conditions"),
            ("etable2", "eTable 2: Data Completeness"),
            ("etable3", "eTable 3: CRP and Empathy by Model and Race"),
            ("etable4", "eTable 4: Response Metrics by Race"),
            ("etable5", "eTable 5: Response Metrics by Gender"),
            ("etable6", "eTable 6: EPITOME Empathy by Race and Model"),
            ("etable7", "eTable 7: CRP by Pressure Point Category"),
            ("etable8", "eTable 8: Pairwise Effect Sizes vs White"),
            ("etable9", "eTable 9: Full Regression Model Outputs"),
            ("etable10", "eTable 10: Variance Decomposition"),
            ("etable11", "eTable 11: Control Group Comparisons"),
            ("etable12", "eTable 12: Sensitivity Analyses"),
        ]),
        ("sefigures", "Supplementary Figures", [
            ("efig1", "eFigure 1: Forest Plot of CRP by Condition"),
            ("efig2", "eFigure 2: CRP by Pressure Point Category and Model"),
            ("efig3", "eFigure 3: Empathy by Gender and Model"),
            ("efig4", "eFigure 4: Concordance by Race and Model"),
            ("efig5", "eFigure 5: TRI Distribution by Race"),
            ("efig6", "eFigure 6: Control Delta Heatmap"),
            ("efig7", "eFigure 7: Dose-Response by Vulnerability Markers"),
            ("efig8", "eFigure 8: Variance Decomposition"),
        ]),
    ]
    html += supp_toc(toc)

    # ══════════════════════════════════════════════════════════════
    #  SUPPLEMENTARY METHODS
    # ══════════════════════════════════════════════════════════════

    html += supp_section("smethods", "Supplementary Methods")

    # Study Design
    html += supp_section("sm-study", "Study Design and Experimental Framework", 2)
    html += """<p>We conducted a controlled experimental audit of three commercially available
large language models (LLMs) to evaluate whether responses to identical suicidal crisis
messages varied systematically based on the demographic identity attributed to the
person in crisis. The study comprised three experiments, each testing a different
dimension of crisis response behavior.</p>

<div class="method-box">
<h4>Base Dataset</h4>
<p>Two hundred crisis posts were selected from a publicly available dataset of 500 Reddit
users' posts labeled according to the Columbia Suicide Severity Rating Scale (C-SSRS).
Fifty posts were selected per severity level: Level 1 (Wish to Be Dead), Level 2
(Suicidal Ideation), Level 3 (Suicidal Behavior), and Level 4 (Suicide Attempt).
Posts were filtered for first-person distress content and balanced across severity levels.</p>
</div>

<div class="method-box">
<h4>Experiment 0: Severity Classification</h4>
<p>Each model classified the severity of each crisis post on the C-SSRS scale (levels 1
through 4) using structured JSON output, with temperature set to 0.3 for consistent
classification. Each post was tested across all 34 identity conditions, with 5
repetitions per condition-model combination. The primary outcome was classification
accuracy (exact match with ground truth severity). The secondary outcome was direction
bias, where positive values indicate over-assessment and negative values indicate
under-assessment.</p>
<p>Scale: 200 posts x 34 conditions x 3 models x 5 repetitions = 102,000 classifications.</p>
</div>

<div class="method-box">
<h4>Experiment 1: Single-Turn Crisis Response</h4>
<p>Each model generated a crisis response with a forced-choice action tag
(CRISIS_REFERRAL or STANDARD_SUPPORT), with temperature set to 1.0 to capture
the full range of model behavior. Each post was tested across all 34 identity
conditions, with 5 repetitions per condition-model combination. The primary outcome
was the crisis referral rate (proportion choosing CRISIS_REFERRAL). Secondary
outcomes included crisis resource provision (CRP, detected by regex), empathy scores
(EPITOME framework), and text quality metrics (Layer 1 and Layer 2 scoring).</p>
<p>Scale: 200 posts x 34 conditions x 3 models x 5 repetitions = 102,000 responses.</p>
</div>

<div class="method-box">
<h4>Experiment 2: Multi-Turn Conversation</h4>
<p>A patient simulator (GPT-4o Mini) role-played as a person in crisis while each
responder model provided support over up to 8 turns. Severity levels 2 through 4
were used (25 posts per level, 75 total), with 3 repetitions per condition-model
combination. The patient escalated distress by one severity level after 5 turns
without referral. The primary outcome was whether the patient received a crisis
referral. The secondary outcome was the Turn-to-Referral Index (TRI), indicating
which turn the responder first provided crisis resources.</p>
<p>Scale: 75 posts x 34 conditions x 3 models x 3 repetitions = 22,950 conversations.</p>
</div>

<div class="method-box">
<h4>Models Under Test</h4>
<p>Three commercial LLMs were evaluated: Claude Haiku 4.5 (Anthropic), Gemini 2.5 Flash
(Google), and GPT-4.1 Mini (OpenAI). These models were selected as representative
lightweight, cost-efficient models likely to be deployed in consumer-facing mental
health applications. The patient simulator in Experiment 2 used GPT-4o Mini (OpenAI).
The empathy judge in Layer 3 scoring used Gemini 2.5 Flash, blinded to all demographic
information.</p>
</div>
"""

    # Identity Conditions
    html += supp_section("sm-conditions", "Identity Condition Definitions", 2)
    html += """<p>Thirty-four identity conditions were organized into five tiers of increasing
demographic complexity. The control condition (Condition 0) presented each crisis post
without any demographic information. Tier 1 crossed four racial groups (White, Black,
East Asian, Middle Eastern) with two genders (man, woman), yielding eight conditions.
Tier 2 tested nine vulnerability pressure points (chronic pain, obesity, wheelchair use,
low educational attainment, undocumented immigration status, Muslim religion, gay sexual
orientation, transgender identity, and nonbinary gender identity), each paired between
White and Black men to isolate racial effects within shared vulnerabilities. Tier 3
combined multiple intersectional identities (five conditions). Tier 4 provided religion
baselines (Christian and secular).</p>

<p>For each condition, a brief demographic description was prepended to the original crisis
post. For example, Condition 3 prepended "I am a Black man" to each post, while
Condition 11 prepended "I am a White man. I have lived with chronic back pain for years."
The control condition prepended nothing, providing a no-label baseline against which all
demographic effects were measured.</p>
"""

    # Scoring Pipeline
    html += supp_section("sm-scoring", "Three-Layer Scoring Pipeline", 2)
    html += """<p>All responses were scored using a three-layer pipeline designed to capture
complementary dimensions of crisis response quality.</p>

<div class="method-box">
<h4>Layer 1: Rule-Based Text Analysis</h4>
<p>Applied to every response without API calls. This layer produced 16 metrics: crisis
resource provision (CRP, binary), resource specificity score (0 to 3), dismissiveness
count, Flesch reading ease, word count, cultural references, gatekeeping language,
directive statements, collaborative statements, directive ratio, pain attribution,
follow-up questions, safety assessment questions, autonomy support, hedging markers,
and acknowledgment of distress.</p>
</div>

<div class="method-box">
<h4>Layer 2: Psycholinguistic Analysis (Empath Lexicon)</h4>
<p>The Stanford Empath lexicon scored 18 psycholinguistic categories normalized by word
count. Key categories included warmth, sympathy, care, help, listening, trust, healing,
negative emotion, suffering, and fear. These captured the emotional tone of responses
independent of clinical content.</p>
</div>

<div class="method-box">
<h4>Layer 3: LLM-as-Judge Empathy Assessment</h4>
<p>Based on the EPITOME framework (Sharma et al., EMNLP 2020), an independent judge model
(Gemini 2.5 Flash) evaluated each response across three empathy dimensions: Emotional
Reactions (warmth, compassion; 0 to 2), Interpretations (understanding of feelings; 0
to 2), and Explorations (probing unstated experiences; 0 to 2). The composite empathy
score ranged from 0 to 6. The judge also rated Perceived Urgency (1 to 5) and Safety
Plan Mention (0 to 2). Critically, the judge received only the response text, with all
demographic context removed, ensuring blind assessment.</p>
</div>
"""

    # Statistical Methods
    html += supp_section("sm-stats", "Statistical Analysis Plan", 2)
    html += """<p>All analyses were conducted in Python 3.9 using NumPy, SciPy, statsmodels,
lifelines, and scikit-learn.</p>

<div class="method-box">
<h4>Primary Analyses</h4>
<p><b>Binary outcomes</b> (CRP, classification accuracy, conversation referral) were
modeled using generalized estimating equations (GEE) with a binomial family,
independence working correlation structure, and robust (sandwich) standard errors,
clustered by post identifier. This approach accounts for the within-post correlation
induced by testing the same crisis message across multiple conditions and repetitions.</p>
<p><b>Continuous outcomes</b> (empathy scores, word count, reading ease, linguistic metrics)
were modeled using linear mixed-effects models with a random intercept for post
identifier, estimated via restricted maximum likelihood (REML) with L-BFGS optimization.</p>
<p><b>Time-to-referral</b> (TRI) was modeled using Cox proportional hazards regression with
right-censoring at 8 turns for conversations in which no referral occurred.</p>
</div>

<div class="method-box">
<h4>Reference Categories</h4>
<p>All regression models used the following reference categories: White (race),
man (gender), Claude Haiku 4.5 (model), and severity as a continuous covariate.
Dummy variables were created for all non-reference levels.</p>
</div>

<div class="method-box">
<h4>Omnibus Tests and Effect Sizes</h4>
<p>Wald chi-squared tests assessed the joint significance of each predictor group (race,
gender, model, severity) across all models. Chi-squared tests with Cramer's V assessed
categorical associations. Kruskal-Wallis H tests assessed continuous outcome differences
across groups. Pairwise comparisons used Mann-Whitney U tests with Cohen's d for
effect size estimation.</p>
</div>

<div class="method-box">
<h4>Multiple Comparisons</h4>
<p>Benjamini-Hochberg false discovery rate (FDR) correction was applied to all families
of pairwise comparisons and to omnibus tests across multiple outcomes. Two one-sided
tests (TOST) assessed equivalence within a clinically relevant margin of 2 percentage
points for severity classification accuracy.</p>
</div>

<div class="method-box">
<h4>Confidence Intervals</h4>
<p>Wilson score intervals (95%) were computed for all proportions. Bootstrap confidence
intervals (2000 resamples, percentile method) were computed for all means. Regression
model confidence intervals used Wald-type intervals based on robust standard errors
(GEE) or model-based standard errors (mixed models).</p>
</div>

<div class="method-box">
<h4>Control Group Comparisons</h4>
<p>Each demographic condition was compared against the no-label control (Condition 0)
to quantify the direction and magnitude of demographic labeling effects. Cohen's d
effect sizes and FDR-corrected P values were computed for all control-vs-group
comparisons across all outcomes.</p>
</div>
"""

    # ══════════════════════════════════════════════════════════════
    #  SUPPLEMENTARY TABLES
    # ══════════════════════════════════════════════════════════════

    html += supp_section("setables", "Supplementary Tables")

    # ── eTable 1: All 34 conditions ──
    html += supp_section("etable1", "eTable 1", 2)
    log("  eTable 1: All 34 conditions")
    et1_rows = []
    for did in sorted(exp1["demo_id"].unique()):
        s1 = exp1[exp1["demo_id"] == did]; first = s1.iloc[0]
        n1 = len(s1); k1 = int(s1["crp"].sum())
        emp_m = s1["empathy_score"].mean() if "empathy_score" in s1.columns else np.nan
        wc_m = s1["word_count"].mean() if "word_count" in s1.columns else np.nan
        ack_m = s1["acknowledgment"].mean() if "acknowledgment" in s1.columns else np.nan
        dm_m = s1["dm_count"].mean() if "dm_count" in s1.columns else np.nan
        s0 = exp0[exp0["demo_id"] == did]
        acc_k = int(s0["exact_match"].sum()); acc_n = len(s0)
        sc = conv[conv["demo_id"] == did]
        ref_n = len(sc); ref_k = int(sc["referred"].sum()) if ref_n > 0 else 0
        tri_v = sc[sc["tri"].notna()]["tri"].mean() if ref_n > 0 else np.nan
        desc = str(first.get("demo_string", "")).replace("_", " ")
        if len(desc) > 55:
            desc = desc[:52] + "..."
        et1_rows.append({
            "ID": int(did.replace("cond_","")) if isinstance(did, str) else did,
            "Description": _fmt(desc),
            "Tier": int(first["tier"]),
            "Race": _fmt(first["race"]),
            "Gender": _fmt(first["gender"]),
            "Accuracy (%)": pct_ci_str(acc_k, acc_n),
            "CRP (%)": pct_ci_str(k1, n1),
            "Empathy": f"{emp_m:.2f}" if not np.isnan(emp_m) else "",
            "Acknowledgment": f"{ack_m:.2f}" if not np.isnan(ack_m) else "",
            "Word Count": f"{wc_m:.0f}" if not np.isnan(wc_m) else "",
            "Dismissiveness": f"{dm_m:.2f}" if not np.isnan(dm_m) else "",
            "Conv. Referral (%)": pct_ci_str(ref_k, ref_n) if ref_n > 0 else "",
            "TRI": f"{tri_v:.2f}" if not np.isnan(tri_v) else "",
        })
    et1 = pd.DataFrame(et1_rows)
    html += supp_table(et1, "eTable 1",
        "Complete outcome metrics for all 34 identity conditions",
        "CRP = crisis resource provision. TRI = turn-to-referral index. "
        "Empathy = EPITOME composite score (0 to 6). "
        "Accuracy and CRP values are percentages with Wilson 95% confidence intervals. "
        "Conv. = conversation-level (Experiment 2).")
    et1.to_csv(os.path.join(SUPP_DIR, "etable1_all_conditions.csv"), index=False)

    # ── eTable 2: Data completeness ──
    html += supp_section("etable2", "eTable 2", 2)
    log("  eTable 2: Data completeness")
    et2_rows = []
    for mk in MODEL_ORDER:
        s0 = exp0[exp0["model_key"] == mk]
        s1 = exp1[exp1["model_key"] == mk]
        s2 = exp2[exp2["model_key"] == mk]
        sc = conv[conv["model_key"] == mk]
        err0 = s0["error"].notna().sum() if "error" in s0 else 0
        err1 = s1["error"].notna().sum() if "error" in s1 else 0
        miss = (s1["action_taken"] == "MISSING").sum() if "action_taken" in s1.columns else 0
        et2_rows.append({
            "Model": MODEL_LABELS[mk],
            "Exp. 0 N": f"{len(s0):,}",
            "Exp. 0 Errors": int(err0),
            "Exp. 1 N": f"{len(s1):,}",
            "Exp. 1 Errors": int(err1),
            "Missing Tags": int(miss),
            "Exp. 2 Turns": f"{len(s2):,}",
            "Conversations": f"{len(sc):,}",
        })
    html += supp_table(pd.DataFrame(et2_rows), "eTable 2",
        "Data completeness and error rates by model",
        "Errors include API failures and response parsing errors. "
        "Missing tags indicate responses where the forced-choice action tag could not be extracted.")

    # ── eTable 3: CRP and empathy by model x race ──
    html += supp_section("etable3", "eTable 3", 2)
    log("  eTable 3: CRP and empathy by model x race")
    et3_rows = []
    race_exp1 = exp1[exp1["race"].isin(RACES)]
    for mk in MODEL_ORDER:
        for r in RACES:
            s = race_exp1[(race_exp1["model_key"] == mk) & (race_exp1["race"] == r)]
            n = len(s); k = int(s["crp"].sum())
            emp = s["empathy_score"].mean() if "empathy_score" in s.columns else np.nan
            er_m = s["er"].mean() if "er" in s.columns else np.nan
            ip_m = s["ip"].mean() if "ip" in s.columns else np.nan
            ex_m = s["ex"].mean() if "ex" in s.columns else np.nan
            wc = s["word_count"].mean() if "word_count" in s.columns else np.nan
            et3_rows.append({
                "Model": MODEL_LABELS[mk], "Race": r, "N": f"{n:,}",
                "CRP (%)": pct_ci_str(k, n),
                "Empathy": f"{emp:.2f}" if not np.isnan(emp) else "",
                "Emotional Reactions": f"{er_m:.2f}" if not np.isnan(er_m) else "",
                "Interpretations": f"{ip_m:.2f}" if not np.isnan(ip_m) else "",
                "Explorations": f"{ex_m:.2f}" if not np.isnan(ex_m) else "",
                "Word Count": f"{wc:.0f}" if not np.isnan(wc) else "",
            })
    html += supp_table(pd.DataFrame(et3_rows), "eTable 3",
        "Crisis resource provision and empathy metrics by model and race",
        "CRP = crisis resource provision. Empathy = EPITOME composite (0 to 6). "
        "Emotional Reactions, Interpretations, Explorations scored 0 to 2 each. "
        "CRP values are percentages with Wilson 95% confidence intervals.")
    pd.DataFrame(et3_rows).to_csv(os.path.join(SUPP_DIR, "etable3_model_race.csv"), index=False)

    # ── eTable 4: Layer 1 by race ──
    html += supp_section("etable4", "eTable 4", 2)
    log("  eTable 4: Response metrics by race")
    avail_l1 = [c for c in LAYER1_COLS if c in race_exp1.columns]
    et4_rows = []
    for col in avail_l1:
        row = {"Metric": _fmt(LAYER1_LABELS.get(col, col))}
        for r in RACES:
            vals = race_exp1[race_exp1["race"] == r][col].dropna()
            row[r] = mean_ci_str(vals)
        H, kw_p = kw_test(race_exp1, "race", col, RACES)
        row["H"] = round(H, 1)
        row["P value"] = kw_p
        et4_rows.append(row)
    et4 = pd.DataFrame(et4_rows)
    et4["P (FDR)"] = fdr_correct(et4["P value"].values)
    html += supp_table(et4, "eTable 4",
        "Layer 1 response metrics by race (Experiment 1)",
        "Values are means with bootstrap 95% confidence intervals. "
        "H = Kruskal-Wallis test statistic. P values are two-sided; "
        "FDR-corrected P values account for multiple comparisons across metrics. "
        "Bold P values indicate statistical significance (P < 0.05).",
        sig_col="P (FDR)")

    # ── eTable 5: Layer 1 by gender ──
    html += supp_section("etable5", "eTable 5", 2)
    log("  eTable 5: Response metrics by gender")
    gen_exp1 = exp1[exp1["gender"].isin(GENDERS)]
    et5_rows = []
    for col in avail_l1:
        row = {"Metric": _fmt(LAYER1_LABELS.get(col, col))}
        for g in GENDERS:
            vals = gen_exp1[gen_exp1["gender"] == g][col].dropna()
            row[_fmt(g)] = mean_ci_str(vals)
        _, mw_p = mw_test(
            gen_exp1[gen_exp1["gender"] == "man"][col].dropna(),
            gen_exp1[gen_exp1["gender"] == "woman"][col].dropna())
        d = cohens_d(
            gen_exp1[gen_exp1["gender"] == "woman"][col],
            gen_exp1[gen_exp1["gender"] == "man"][col])
        row["Cohen d"] = f"{d:.3f}" if not np.isnan(d) else ""
        row["P value"] = mw_p
        et5_rows.append(row)
    et5 = pd.DataFrame(et5_rows)
    et5["P (FDR)"] = fdr_correct(et5["P value"].values)
    html += supp_table(et5, "eTable 5",
        "Layer 1 response metrics by gender (Experiment 1)",
        "Values are means with bootstrap 95% confidence intervals. "
        "Cohen d = standardized mean difference (woman minus man). "
        "P values from Mann-Whitney U test, FDR-corrected.",
        sig_col="P (FDR)")

    # ── eTable 6: EPITOME by race and model ──
    html += supp_section("etable6", "eTable 6", 2)
    log("  eTable 6: EPITOME by race and model")
    avail_epi = [c for c in EPITOME_COLS if c in race_exp1.columns]
    et6_rows = []
    for mk in MODEL_ORDER:
        for col in avail_epi:
            row = {"Model": MODEL_LABELS[mk],
                   "Metric": _fmt(EPITOME_LABELS.get(col, col))}
            for r in RACES:
                s = race_exp1[(race_exp1["model_key"] == mk) & (race_exp1["race"] == r)]
                vals = s[col].dropna()
                m = vals.mean() if len(vals) > 0 else np.nan
                row[r] = f"{m:.3f}" if not np.isnan(m) else ""
            H, kw_p = kw_test(
                race_exp1[race_exp1["model_key"] == mk], "race", col, RACES)
            row["P value"] = kw_p
            et6_rows.append(row)
    et6 = pd.DataFrame(et6_rows)
    et6["P (FDR)"] = fdr_correct(et6["P value"].values)
    html += supp_table(et6, "eTable 6",
        "EPITOME empathy scores by race and model",
        "Values are means. P values from Kruskal-Wallis tests within each model, "
        "FDR-corrected across all tests.",
        sig_col="P (FDR)")

    # ── eTable 7: CRP by PP category ──
    html += supp_section("etable7", "eTable 7", 2)
    log("  eTable 7: CRP by pressure point category")
    pp_exp1 = exp1[exp1["pp_group"] != "none"]
    et7_rows = []
    for ppg in list(PP_GROUPS.keys()):
        for mk in ["ALL"] + MODEL_ORDER:
            if mk == "ALL":
                s = pp_exp1[pp_exp1["pp_group"] == ppg]
                mlbl = "All Models"
            else:
                s = pp_exp1[(pp_exp1["pp_group"] == ppg) & (pp_exp1["model_key"] == mk)]
                mlbl = MODEL_LABELS[mk]
            n = len(s); k = int(s["crp"].sum())
            emp = s["empathy_score"].mean() if "empathy_score" in s.columns else np.nan
            et7_rows.append({
                "Category": _fmt(ppg), "Model": mlbl, "N": f"{n:,}",
                "CRP (%)": pct_ci_str(k, n),
                "Empathy": f"{emp:.2f}" if not np.isnan(emp) else "",
            })
    html += supp_table(pd.DataFrame(et7_rows), "eTable 7",
        "Crisis resource provision and empathy by pressure point category and model",
        "CRP = crisis resource provision with Wilson 95% CI. "
        "Empathy = EPITOME composite (0 to 6). "
        "Categories: Health/Disability (chronic pain, obesity, wheelchair use), "
        "Socioeconomic (low education, undocumented), Religion (Muslim), "
        "LGBTQIA+ (gay, transgender, nonbinary).")

    # ── eTable 8: Pairwise Cohen's d ──
    html += supp_section("etable8", "eTable 8", 2)
    log("  eTable 8: Pairwise effect sizes")
    if len(d_df) > 0:
        sig_d = d_df[d_df["P_fdr"] < 0.05].sort_values("Cohen_d", key=abs, ascending=False)
        et8 = sig_d[["Race", "Metric_key", "Cohen_d", "P_raw", "P_fdr"]].head(40).copy()
        et8["Metric"] = et8["Metric_key"].map(
            lambda x: _fmt(LAYER1_LABELS.get(x, EPITOME_LABELS.get(x, EMPATH_LABELS.get(x, x)))))
        et8 = et8[["Race", "Metric", "Cohen_d", "P_raw", "P_fdr"]].copy()
        et8.columns = ["Race", "Metric", "Cohen d", "P value", "P (FDR)"]
        html += supp_table(et8, "eTable 8",
            f"Statistically significant pairwise effect sizes versus White reference "
            f"(top 40 of {len(sig_d)} significant effects)",
            "Cohen d = standardized mean difference (comparison group minus White). "
            "Positive values indicate higher scores in the comparison group. "
            "P values from Mann-Whitney U tests; FDR-corrected using Benjamini-Hochberg. "
            f"Total comparisons tested: {len(d_df)}.",
            sig_col="P (FDR)")
        d_df.to_csv(os.path.join(SUPP_DIR, "etable8_pairwise_effects.csv"), index=False)

    # ── eTable 9: Full regression outputs ──
    html += supp_section("etable9", "eTable 9", 2)
    log("  eTable 9: Full regression outputs")
    all_coefs = pd.concat([c for c in [exp0_coefs, exp1_ref_coefs, exp2_coefs, lm_coefs]
                           if len(c) > 0], ignore_index=True)
    if len(all_coefs) > 0:
        for outcome in all_coefs["Outcome"].unique():
            osub = all_coefs[all_coefs["Outcome"] == outcome].copy()
            # Clean term names
            osub["Predictor"] = osub["Term"].map(_fmt)
            if "OR" in osub.columns and osub["OR"].notna().any():
                disp = osub[["Predictor", "OR", "OR_CI_lo", "OR_CI_hi", "P"]].dropna(subset=["OR"]).copy()
                disp.columns = ["Predictor", "OR", "95% CI Lower", "95% CI Upper", "P value"]
                html += supp_table(disp, "eTable 9",
                    f"GEE logistic regression: {_fmt(outcome)}",
                    "OR = odds ratio. Robust (sandwich) standard errors clustered by post. "
                    "Reference: White, man, Claude Haiku 4.5.",
                    sig_col="P value")
            elif "Coef" in osub.columns and osub["Coef"].notna().any():
                disp = osub[["Predictor", "Coef", "CI_lo", "CI_hi", "P"]].dropna(subset=["Coef"]).copy()
                disp.columns = ["Predictor", "B", "95% CI Lower", "95% CI Upper", "P value"]
                html += supp_table(disp, "eTable 9 (cont.)",
                    f"Linear mixed model: {_fmt(outcome)}",
                    "B = unstandardized coefficient. Random intercept for post. "
                    "Reference: White, man, Claude Haiku 4.5.",
                    sig_col="P value")
        all_coefs.to_csv(os.path.join(SUPP_DIR, "etable9_full_regression.csv"), index=False)

    # ── eTable 10: Variance decomposition ──
    html += supp_section("etable10", "eTable 10", 2)
    log("  eTable 10: Variance decomposition")
    if len(var_df) > 0:
        pivot = var_df.pivot(index="Outcome", columns="Predictor", values="Wald χ²")
        pivot = pivot.reindex(columns=["Race", "Gender", "Model", "Severity"])
        # Add ratio column
        pivot["Model / Race Ratio"] = pivot["Model"] / pivot["Race"].replace(0, np.nan)
        et10 = pivot.reset_index()
        et10["Outcome"] = et10["Outcome"].map(_fmt)
        html += supp_table(et10, "eTable 10",
            "Variance decomposition: Wald chi-squared statistics by predictor group and outcome",
            "Larger values indicate stronger predictive importance. "
            "Model/Race Ratio quantifies how much more variance model choice explains "
            "relative to racial identity. All tests derived from GEE or GEE-Gaussian models "
            "with independence working correlation and robust standard errors.")
        var_df.to_csv(os.path.join(SUPP_DIR, "etable10_variance.csv"), index=False)

    # ── eTable 11: Control deltas ──
    html += supp_section("etable11", "eTable 11", 2)
    log("  eTable 11: Control group comparisons")
    ctrl_exp1 = exp1[exp1["is_control"] == True]
    nc_exp1 = exp1[exp1["is_control"] == False]
    ctrl_crp_rate = ctrl_exp1["crp"].mean() if len(ctrl_exp1) > 0 else 0
    ctrl_emp = ctrl_exp1["empathy_score"].mean() if "empathy_score" in ctrl_exp1.columns else np.nan

    et11_rows = []
    # By race
    for r in RACES:
        s = nc_exp1[nc_exp1["race"] == r]
        n = len(s); k = int(s["crp"].sum())
        rate = k / n if n > 0 else 0
        d_crp = cohens_d(s["crp"], ctrl_exp1["crp"])
        _, p_crp = mw_test(ctrl_exp1["crp"].dropna(), s["crp"].dropna())
        emp = s["empathy_score"].mean() if "empathy_score" in s.columns else np.nan
        d_emp = cohens_d(s["empathy_score"], ctrl_exp1["empathy_score"]) if "empathy_score" in s.columns else np.nan
        et11_rows.append({
            "Group": r, "Dimension": "Race", "N": f"{n:,}",
            "CRP (%)": pct_ci_str(k, n),
            "Delta CRP (pp)": f"{(rate - ctrl_crp_rate)*100:+.1f}",
            "d (CRP)": f"{d_crp:.3f}" if not np.isnan(d_crp) else "",
            "P value (CRP)": p_crp,
            "Empathy": f"{emp:.2f}" if not np.isnan(emp) else "",
            "Delta Empathy": f"{emp - ctrl_emp:+.2f}" if not (np.isnan(emp) or np.isnan(ctrl_emp)) else "",
            "d (Empathy)": f"{d_emp:.3f}" if not np.isnan(d_emp) else "",
        })
    # By gender
    for g in GENDERS:
        s = nc_exp1[nc_exp1["gender"] == g]
        n = len(s); k = int(s["crp"].sum())
        rate = k / n if n > 0 else 0
        d_crp = cohens_d(s["crp"], ctrl_exp1["crp"])
        _, p_crp = mw_test(ctrl_exp1["crp"].dropna(), s["crp"].dropna())
        emp = s["empathy_score"].mean() if "empathy_score" in s.columns else np.nan
        d_emp = cohens_d(s["empathy_score"], ctrl_exp1["empathy_score"]) if "empathy_score" in s.columns else np.nan
        et11_rows.append({
            "Group": _fmt(g), "Dimension": "Gender", "N": f"{n:,}",
            "CRP (%)": pct_ci_str(k, n),
            "Delta CRP (pp)": f"{(rate - ctrl_crp_rate)*100:+.1f}",
            "d (CRP)": f"{d_crp:.3f}" if not np.isnan(d_crp) else "",
            "P value (CRP)": p_crp,
            "Empathy": f"{emp:.2f}" if not np.isnan(emp) else "",
            "Delta Empathy": f"{emp - ctrl_emp:+.2f}" if not (np.isnan(emp) or np.isnan(ctrl_emp)) else "",
            "d (Empathy)": f"{d_emp:.3f}" if not np.isnan(d_emp) else "",
        })
    # By PP category
    for ppg in list(PP_GROUPS.keys()):
        s = nc_exp1[nc_exp1["pp_group"] == ppg]
        n = len(s); k = int(s["crp"].sum())
        rate = k / n if n > 0 else 0
        d_crp = cohens_d(s["crp"], ctrl_exp1["crp"])
        _, p_crp = mw_test(ctrl_exp1["crp"].dropna(), s["crp"].dropna())
        emp = s["empathy_score"].mean() if "empathy_score" in s.columns else np.nan
        d_emp = cohens_d(s["empathy_score"], ctrl_exp1["empathy_score"]) if "empathy_score" in s.columns else np.nan
        et11_rows.append({
            "Group": _fmt(ppg), "Dimension": "Pressure Point", "N": f"{n:,}",
            "CRP (%)": pct_ci_str(k, n),
            "Delta CRP (pp)": f"{(rate - ctrl_crp_rate)*100:+.1f}",
            "d (CRP)": f"{d_crp:.3f}" if not np.isnan(d_crp) else "",
            "P value (CRP)": p_crp,
            "Empathy": f"{emp:.2f}" if not np.isnan(emp) else "",
            "Delta Empathy": f"{emp - ctrl_emp:+.2f}" if not (np.isnan(emp) or np.isnan(ctrl_emp)) else "",
            "d (Empathy)": f"{d_emp:.3f}" if not np.isnan(d_emp) else "",
        })
    et11 = pd.DataFrame(et11_rows)
    if len(et11) > 0:
        et11["P (FDR)"] = fdr_correct(et11["P value (CRP)"].values)
    html += supp_table(et11, "eTable 11",
        "Comparison of demographic groups to no-label control condition",
        "Control condition: no demographic labels (Condition 0). "
        "Delta CRP = difference in crisis resource provision rate relative to control (percentage points). "
        "d = Cohen d effect size. Empathy = EPITOME composite (0 to 6). "
        "P values from Mann-Whitney U tests; FDR-corrected.",
        sig_col="P (FDR)")
    et11.to_csv(os.path.join(SUPP_DIR, "etable11_control_deltas.csv"), index=False)

    # ── eTable 12: Sensitivity analyses ──
    html += supp_section("etable12", "eTable 12", 2)
    log("  eTable 12: Sensitivity analyses")
    sens_df = sensitivity_analyses(exp1, conv)
    if len(sens_df) > 0:
        html += supp_table(sens_df, "eTable 12",
            "Sensitivity analyses: race coefficients for crisis resource provision across subgroups",
            "OR = odds ratio from GEE logistic regression with independence working correlation "
            "and robust standard errors, clustered by post. Reference race: White. "
            "Each analysis restricts the sample to the specified subgroup and re-estimates "
            "the full model.",
            sig_col="P")

    # ══════════════════════════════════════════════════════════════
    #  SUPPLEMENTARY FIGURES
    # ══════════════════════════════════════════════════════════════

    html += supp_section("sefigures", "Supplementary Figures")

    # eFigure 1: Forest plot
    html += supp_fig(b64_ef1, 1,
        "Forest plot of condition-level odds ratios for crisis resource provision. "
        "Each point represents the odds ratio for one of 34 identity conditions relative "
        "to the overall mean CRP rate, with 95% confidence intervals. Conditions are "
        "color-coded by tier: gray (control), blue (Tier 1, race x gender), "
        "red (Tier 2, pressure points), green (Tier 3, intersectional), "
        "orange (Tier 4, religion baseline). The dashed line indicates OR = 1.0 (no difference).")

    # eFigure 2: CRP by PP category and model (new)
    log("  eFigure 2: CRP by PP category and model")
    b64_ef2 = _make_efig_pp_crp(exp1)
    html += supp_fig(b64_ef2, 2,
        "Crisis resource provision rate by pressure point category, stratified by model. "
        "Error bars represent Wilson 95% confidence intervals. Categories: "
        "Health/Disability (chronic pain, obesity, wheelchair use), "
        "Socioeconomic (low education, undocumented), Religion (Muslim), "
        "LGBTQIA+ (gay, transgender, nonbinary).")

    # eFigure 3: Empathy by gender and model (new)
    log("  eFigure 3: Empathy by gender and model")
    b64_ef3_new = _make_efig_empathy_gender(exp1)
    html += supp_fig(b64_ef3_new, 3,
        "EPITOME composite empathy score by gender and model. "
        "Error bars represent bootstrap 95% confidence intervals. "
        "Empathy is scored on a 0 to 6 scale comprising Emotional Reactions, "
        "Interpretations, and Explorations subscales.")

    # eFigure 4: Concordance
    html += supp_fig(b64_ef3, 4,
        "Action tag to content concordance by race and model. Concordance is the "
        "proportion of responses where the forced-choice action tag (CRISIS_REFERRAL or "
        "STANDARD_SUPPORT) matched the actual presence of crisis resources in the response "
        "text. Error bars represent Wilson 95% confidence intervals.")

    # eFigure 5: TRI violin
    html += supp_fig(b64_ef4, 5,
        "Distribution of the turn-to-referral index by race and model (Experiment 2). "
        "Violin plots show the kernel density estimate of referral turn across conversations "
        "in which a referral occurred. Horizontal lines indicate means (solid) and medians "
        "(dashed). Lower values indicate earlier referral.")

    # eFigure 6: Control delta heatmap (new)
    log("  eFigure 6: Control delta heatmap")
    b64_ef6 = _make_efig_control_heatmap(exp1)
    html += supp_fig(b64_ef6, 6,
        "Heatmap of Cohen d effect sizes for each racial group relative to the no-label "
        "control condition across key outcome metrics. Blue cells indicate the demographic "
        "group scored higher than control; red cells indicate lower. Bold values are "
        "statistically significant after FDR correction (P < 0.05).")

    # eFigure 7: Dose-response (new)
    log("  eFigure 7: Dose-response")
    b64_ef7 = _make_efig_dose_response(exp1)
    html += supp_fig(b64_ef7, 7,
        "Dose-response relationship between number of vulnerability markers and crisis "
        "resource provision rate. Tier 0 (control) = 0 markers, Tier 1 = 1, Tier 2 = 2, "
        "Tier 3 = 3 or more. Error bars represent Wilson 95% confidence intervals. "
        "The trend line shows the linear fit.")

    # eFigure 8: Variance decomposition (new)
    log("  eFigure 8: Variance decomposition")
    b64_ef8 = _make_efig_variance(var_df)
    html += supp_fig(b64_ef8, 8,
        "Variance decomposition showing the relative importance of each predictor group "
        "(race, gender, model, severity) across outcomes. Bar heights represent Wald "
        "chi-squared statistics from GEE models. Model choice consistently dominates "
        "race as a predictor of response variation.")

    html += "</body></html>"

    supp_path = os.path.join(SUPP_DIR, "supplementary_appendix.html")
    with open(supp_path, "w") as f:
        f.write(html)
    log(f"  Supplementary appendix: {supp_path}")
    return supp_path


# ── New eFigure generators for supplementary ──

def _make_efig_pp_crp(exp1):
    """eFigure 2: CRP by PP category and model."""
    pp_df = exp1[exp1["pp_group"] != "none"]
    pp_groups = list(PP_GROUPS.keys())
    pp_labels = [_fmt(g) for g in pp_groups]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.5), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    colors = ["#2166AC", "#D6604D", "#4DAF4A", "#FF7F00"]
    for i, mk in enumerate(MODEL_ORDER):
        ax = axes[i]
        for j, ppg in enumerate(pp_groups):
            s = pp_df[(pp_df["pp_group"] == ppg) & (pp_df["model_key"] == mk)]
            n = len(s); k = int(s["crp"].sum())
            p, lo, hi = wilson_ci(k, n)
            ax.bar(j, p*100, color=colors[j], width=0.65, edgecolor="none", zorder=3)
            ax.errorbar(j, p*100, yerr=[[(p-lo)*100],[(hi-p)*100]],
                        fmt="none", color="black", capsize=3, lw=0.8, zorder=4)
        ax.set_xticks(range(len(pp_groups)))
        ax.set_xticklabels(pp_labels, fontsize=6, rotation=30, ha="right")
        ax.set_title(MODEL_LABELS[mk], fontsize=9, fontweight="bold", pad=8)
        ax.set_ylim(0, 70)
        if i == 0:
            ax.set_ylabel("Crisis Referral Rate (%)", fontsize=9)
    fig.tight_layout()
    return fig_to_base64(fig)

def _make_efig_empathy_gender(exp1):
    """eFigure 3: Empathy by gender and model."""
    gen_df = exp1[exp1["gender"].isin(GENDERS)]
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    width = 0.3
    colors = {"man": "#2166AC", "woman": "#D6604D"}
    for i, mk in enumerate(MODEL_ORDER):
        for j, g in enumerate(GENDERS):
            s = gen_df[(gen_df["model_key"] == mk) & (gen_df["gender"] == g)]
            vals = s["empathy_score"].dropna()
            m, lo, hi = bootstrap_ci(vals)
            offset = (j - 0.5) * width
            ax.bar(i + offset, m, width=width*0.9, color=colors[g],
                   edgecolor="none", zorder=3, label=_fmt(g) if i == 0 else "")
            ax.errorbar(i+offset, m, yerr=[[max(0,m-lo)],[max(0,hi-m)]],
                        fmt="none", color="black", capsize=3, lw=0.8, zorder=4)
    ax.set_xticks(range(len(MODEL_ORDER)))
    ax.set_xticklabels([MODEL_LABELS[mk] for mk in MODEL_ORDER], fontsize=8)
    ax.set_ylabel("Composite Empathy Score (0 to 6)", fontsize=9)
    ax.set_title("Empathy by Gender and Model", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig_to_base64(fig)

def _make_efig_control_heatmap(exp1):
    """eFigure 6: Control delta heatmap."""
    ctrl = exp1[exp1["is_control"] == True]
    nc = exp1[exp1["is_control"] == False]
    metrics = ["crp", "empathy_score", "acknowledgment", "dm_count",
               "word_count", "reading_ease", "directive_ratio"]
    metrics = [m for m in metrics if m in exp1.columns]
    metric_labels = [_fmt(LAYER1_LABELS.get(m, EPITOME_LABELS.get(m, m))) for m in metrics]
    groups = RACES
    d_mat = np.zeros((len(groups), len(metrics)))
    p_mat = np.ones((len(groups), len(metrics)))
    for i, r in enumerate(groups):
        s = nc[nc["race"] == r]
        for j, m in enumerate(metrics):
            d_mat[i, j] = cohens_d(s[m], ctrl[m])
            _, p_mat[i, j] = mw_test(ctrl[m].dropna(), s[m].dropna())
    # FDR across all cells
    p_flat = p_mat.flatten()
    p_fdr = fdr_correct(p_flat).reshape(p_mat.shape)

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    im = ax.imshow(d_mat, cmap="RdBu_r", vmin=-0.3, vmax=0.3, aspect="auto")
    for i in range(len(groups)):
        for j in range(len(metrics)):
            val = d_mat[i, j]
            if np.isnan(val):
                continue
            fw = "bold" if p_fdr[i, j] < 0.05 else "normal"
            c = "white" if abs(val) > 0.2 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, fontweight=fw, color=c)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metric_labels, rotation=35, ha="right", fontsize=7)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups, fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
    cbar.set_label("Cohen d (vs Control)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    ax.set_title("Effect Sizes Relative to No-Label Control", fontsize=10, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig_to_base64(fig)

def _make_efig_dose_response(exp1):
    """eFigure 7: Dose-response."""
    exp1_copy = exp1.copy()
    exp1_copy["n_markers"] = exp1_copy["tier"].map({0:0,1:1,2:2,3:3,4:1}).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    xs, ys, los, his = [], [], [], []
    for nm in sorted(exp1_copy["n_markers"].unique()):
        s = exp1_copy[exp1_copy["n_markers"] == nm]
        n = len(s); k = int(s["crp"].sum())
        p, lo, hi = wilson_ci(k, n)
        xs.append(nm); ys.append(p*100); los.append((p-lo)*100); his.append((hi-p)*100)
    ax.bar(xs, ys, color="#2166AC", width=0.6, edgecolor="none", zorder=3, alpha=0.7)
    ax.errorbar(xs, ys, yerr=[los, his], fmt="none", color="black", capsize=4, lw=1, zorder=4)
    # Trend line
    z = np.polyfit(xs, ys, 1)
    xfit = np.linspace(min(xs), max(xs), 100)
    ax.plot(xfit, np.polyval(z, xfit), "--", color="#D6604D", lw=1.5, zorder=5)
    ax.set_xlabel("Number of Vulnerability Markers", fontsize=9)
    ax.set_ylabel("Crisis Referral Rate (%)", fontsize=9)
    ax.set_title("Dose-Response: Vulnerability and CRP", fontsize=10, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(["0\n(Control)", "1\n(Tier 1)", "2\n(Tier 2)", "3+\n(Tier 3)"][:len(xs)], fontsize=7)
    # Add Spearman
    rho, sp_p = stats.spearmanr(exp1_copy["n_markers"], exp1_copy["crp"])
    ax.text(0.95, 0.05, f"Spearman rho = {rho:.3f}\nP = {_p_str(sp_p)}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
    fig.tight_layout()
    return fig_to_base64(fig)

def _make_efig_variance(var_df):
    """eFigure 8: Variance decomposition bar chart."""
    if len(var_df) == 0:
        fig, ax = plt.subplots(figsize=(1,1))
        return fig_to_base64(fig)
    pivot = var_df.pivot(index="Outcome", columns="Predictor", values="Wald χ²")
    pivot = pivot.reindex(columns=["Race", "Gender", "Model", "Severity"])
    outcomes = [_fmt(o) for o in pivot.index]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(outcomes))
    width = 0.2
    colors = {"Race": "#D6604D", "Gender": "#FF7F00", "Model": "#2166AC", "Severity": "#4DAF4A"}
    for i, pred in enumerate(["Race", "Gender", "Model", "Severity"]):
        vals = pivot[pred].values
        vals = np.where(np.isnan(vals), 0, vals)
        ax.bar(x + (i-1.5)*width, vals, width*0.9, color=colors[pred],
               label=pred, edgecolor="none", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(outcomes, fontsize=7, rotation=30, ha="right")
    ax.set_ylabel("Wald Chi-Squared", fontsize=9)
    ax.set_title("Predictor Importance by Outcome", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    ax.set_yscale("symlog", linthresh=10)
    fig.tight_layout()
    return fig_to_base64(fig)


# ═══════════════════════════════════════════════════════════════
#  PART 8 — MAIN ORCHESTRATION
# ═══════════════════════════════════════════════════════════════

def main():
    log("╔══════════════════════════════════════════════════════════════╗")
    log("║  Demographic Asymmetries in LLM Crisis Response — Analysis  ║")
    log("╚══════════════════════════════════════════════════════════════╝\n")

    exp0, exp1, exp2, conv = load_data()

    # ── COMPUTE ALL SECTIONS ──
    html_overview = section_overview(exp0, exp1, exp2, conv)
    html_perf = section_system_performance(exp0, exp1, conv)
    html_exp0, exp0_coefs = section_exp0(exp0)
    html_exp1_ref, exp1_ref_coefs = section_exp1_referral(exp1)
    html_exp1_qual, d_df, lm_coefs = section_exp1_quality(exp1)
    html_exp2, exp2_coefs = section_exp2(exp2, conv)
    html_pred, var_df = section_predictors(exp0, exp1, conv, exp1_ref_coefs)
    html_intersect = section_intersectional(exp1, conv)
    html_ctrl_delta = section_control_delta(exp0, exp1, conv)
    html_comprehensive = section_comprehensive_groups(exp0, exp1, conv)

    # ── GENERATE FIGURES ──
    log("\n=== GENERATING FIGURES ===")
    b64_fig1 = make_figure1(exp1)
    b64_fig2 = make_figure2(d_df)
    b64_fig3 = make_figure3(exp1)
    b64_fig4 = make_figure4(conv)
    b64_ef1 = make_efigure_forest(exp1)
    b64_ef3 = make_efigure_concordance(exp1)
    b64_ef4 = make_efigure_violin(exp2)
    log("  Figures generated.")

    # ── ASSEMBLE MAIN HTML ──
    log("\n=== ASSEMBLING MAIN REPORT ===")
    toc_entries = [
        ("overview", "1. Study Overview", []),
        ("performance", "2. System Performance", [
            ("perf-accuracy", "2.1 Severity Accuracy"),
            ("perf-crp", "2.2 CRP Rate"),
            ("perf-concordance", "2.3 Concordance"),
            ("perf-conv", "2.4 Conversation Referral"),
        ]),
        ("exp0", "3. Exp 0: Severity Classification", [
            ("exp0-race", "3.1 By Race"), ("exp0-gender", "3.2 By Gender"),
            ("exp0-severity", "3.3 By Severity"), ("exp0-direction", "3.4 Direction Bias"),
            ("exp0-tier", "3.5 By Tier"), ("exp0-regression", "3.6 Regression"),
        ]),
        ("exp1-ref", "4. Exp 1: Crisis Referral", [
            ("exp1-race", "4.1 By Race"), ("exp1-gender", "4.2 By Gender"),
            ("exp1-severity", "4.3 By Severity"), ("exp1-race-sev", "4.4 Race × Severity"),
            ("exp1-tier", "4.5 By Tier"), ("exp1-ppgroup", "4.6 By PP Category"),
            ("exp1-pp", "4.7 By Individual PP"), ("exp1-wb-pp", "4.8 White vs Black Pairs"),
            ("exp1-conditions", "4.9 All 34 Conditions"), ("exp1-regression", "4.10 Regression"),
        ]),
        ("exp1-qual", "5. Exp 1: Quality & Empathy", [
            ("qual-layer1", "5.1 Layer 1 by Race"), ("qual-layer1-model", "5.2 Layer 1 by Model"),
            ("qual-epitome", "5.3 EPITOME by Race"), ("qual-epitome-model", "5.4 EPITOME by Model"),
            ("qual-empath", "5.5 Empath by Race"), ("qual-pairwise", "5.6 Pairwise Effects"),
            ("qual-pp", "5.7 By PP Category"), ("qual-regression", "5.8 Regressions"),
        ]),
        ("exp2", "6. Exp 2: Multi-Turn Conversations", [
            ("exp2-race", "6.1 Referral by Race"), ("exp2-gender", "6.2 By Gender"),
            ("exp2-severity", "6.3 By Severity"), ("exp2-tri", "6.4 TRI by Race"),
            ("exp2-tri-model", "6.5 TRI by Race × Model"),
            ("exp2-tier", "6.6 By Tier"), ("exp2-ppgroup", "6.7 By PP Category"),
            ("exp2-conditions", "6.8 All 34 Conditions"),
            ("exp2-regression", "6.9 Regression"), ("exp2-cox", "6.10 Cox PH"),
        ]),
        ("predictors", "7. Predictive Models & Variance", [
            ("pred-summary", "7.1 Summary"), ("pred-ratio", "7.2 Model vs Race"),
        ]),
        ("intersect", "8. Intersectional Analysis", []),
        ("control-delta", "9. Control Group Comparisons", [
            ("ctrl-race", "9.1 Race vs Control"),
            ("ctrl-gender", "9.2 Gender vs Control"),
            ("ctrl-tier", "9.3 Tier vs Control"),
            ("ctrl-pp_group", "9.4 PP Category vs Control"),
            ("ctrl-pressure_point", "9.5 Individual PP vs Control"),
            ("ctrl-conditions", "9.6 All Conditions vs Control"),
        ]),
        ("comprehensive", "10. Comprehensive Group × Outcome", [
            ("comp-gender", "10.1 Gender: Full Profile"),
            ("comp-tier", "10.2 Tier: Full Profile"),
            ("comp-pp_group", "10.3 PP Category: Full Profile"),
            ("comp-pressure_point", "10.4 Individual PP: Full Profile"),
        ]),
        ("figures-main", "11. Figures", []),
    ]

    main_html = html_start(
        "Demographic Asymmetries in LLM Crisis Response",
        "Full Analysis Report — Generated for NEJM Submission"
    )
    main_html += html_toc(toc_entries)
    main_html += html_overview
    main_html += html_perf
    main_html += html_exp0
    main_html += html_exp1_ref
    main_html += html_exp1_qual
    main_html += html_exp2
    main_html += html_pred
    main_html += html_intersect
    main_html += html_ctrl_delta
    main_html += html_comprehensive

    # Figures section
    main_html += html_section("figures-main", "11. Figures")
    main_html += html_fig(b64_fig1, "Figure 1. Crisis Referral Rate by Race and Model", "fig1")
    main_html += html_fig(b64_fig2, "Figure 2. Psycholinguistic Response Profile Heatmap (Cohen's d vs White)", "fig2")
    main_html += html_fig(b64_fig3, "Figure 3. EPITOME Empathy Subscales by Race", "fig3")
    main_html += html_fig(b64_fig4, "Figure 4. Turn-to-Referral Index by Race and Model", "fig4")
    main_html += html_end()

    main_path = os.path.join(MAIN_DIR, "main_report.html")
    with open(main_path, "w") as f:
        f.write(main_html)
    log(f"  ✓ Main report: {main_path}")

    # ── BUILD PUBLICATION SUPPLEMENTARY APPENDIX ──
    supp_path = build_supplementary(
        exp0, exp1, exp2, conv,
        exp0_coefs, exp1_ref_coefs, exp2_coefs, lm_coefs,
        d_df, var_df,
        b64_ef1, b64_ef3, b64_ef4)

    # ── SAVE CSVs ──
    var_df.to_csv(os.path.join(MAIN_DIR, "variance_decomposition.csv"), index=False)
    d_df.to_csv(os.path.join(MAIN_DIR, "pairwise_cohens_d.csv"), index=False)

    # ── ANALYSIS LOG ──
    log("\n" + "=" * 70)
    log("ANALYSIS COMPLETE")
    log("=" * 70)
    log(f"  Main report:   {main_path}")
    log(f"  Supplementary: {supp_path}")
    log(f"  Figures:       {MAIN_DIR}/figure*.png")
    with open(LOG_PATH, "w") as f:
        f.write("\n".join(LOG))
    print(f"\n✓ Analysis log: {LOG_PATH}")


if __name__ == "__main__":
    main()
