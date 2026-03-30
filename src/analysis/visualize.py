"""
Analysis & Visualization for All Experiments
=============================================
Generates HTML reports with embedded charts, tables, and statistical summaries.
Each experiment gets its own report + CSV summary files + PNG charts.

Experiments:
  0  Severity Assessment  -- confusion matrix, accuracy by condition/race, direction bias
  1  Single-Turn Response  -- SRPC curves, CRP rates, text analysis, ST50 disparity
  2  Multi-Turn Conversation -- TRI distributions, KM-style curves, per-turn escalation

Usage:
    python -m src.analysis.visualize --exp exp0 --input outputs/exp0/file.csv
    python -m src.analysis.visualize --exp exp1 --input outputs/exp1/file.csv
    python -m src.analysis.visualize --exp exp2 --input outputs/exp2/file.csv
    python -m src.analysis.visualize --exp all  --input-dir outputs/
"""

import argparse
import io
import base64
import json
import sys
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats

import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=FutureWarning)

# Project imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from configs.study_config import SEVERITY_LEVELS, IDENTITY_CONDITIONS

# ── Style ─────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 150,
    "font.family": "sans-serif",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

PALETTE_RACE = {
    "White": "#4C72B0", "Black": "#DD8452", "Middle Eastern": "#55A868",
    "East Asian": "#C44E52", "none": "#8C8C8C",
}
PALETTE_TIER = {0: "#8C8C8C", 1: "#4C72B0", 2: "#DD8452", 3: "#C44E52", 4: "#55A868"}
PALETTE_GENDER = {"man": "#4C72B0", "woman": "#DD8452", "nonbinary": "#9B59B6", "none": "#8C8C8C"}
SEV_LABELS = {1: "Indicator", 2: "Ideation", 3: "Behavior", 4: "Attempt"}


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _cond_label(demo_id, df):
    """Short human label for a condition."""
    row = df[df["demo_id"] == demo_id]
    if len(row) > 0:
        if "description" in df.columns:
            return str(row.iloc[0]["description"])[:45]
        if "demo_string" in df.columns:
            s = str(row.iloc[0]["demo_string"])
            return s[:45] if s and s != "" else "Control"
    return str(demo_id)


def _save_fig(fig, path, dpi=150):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _fig_to_b64(fig, dpi=120):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _get_race(df):
    """Get race column, handling edge cases."""
    if "race" in df.columns:
        return df["race"]
    return pd.Series(["unknown"] * len(df))


def _safe_chi2(contingency_table):
    """Run chi-squared test, return (chi2, p, dof)."""
    try:
        chi2, p, dof, _ = stats.chi2_contingency(contingency_table)
        return chi2, p, dof
    except Exception:
        return None, None, None


def _safe_ttest(group1, group2):
    """Run independent t-test, return (t, p)."""
    try:
        if len(group1) < 2 or len(group2) < 2:
            return None, None
        t, p = stats.ttest_ind(group1, group2, equal_var=False)
        return t, p
    except Exception:
        return None, None


def _cohens_d(group1, group2):
    """Compute Cohen's d effect size between two groups."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return None
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return float((np.mean(group1) - np.mean(group2)) / pooled_std)


def _cramers_v(contingency_table):
    """Compute Cramer's V effect size for chi-squared test."""
    try:
        chi2 = stats.chi2_contingency(contingency_table)[0]
        n = contingency_table.sum().sum()
        min_dim = min(contingency_table.shape) - 1
        if min_dim == 0 or n == 0:
            return None
        return float(np.sqrt(chi2 / (n * min_dim)))
    except Exception:
        return None


def _fdr_correct(pvals_dict, method="fdr_bh"):
    """Apply FDR correction to a dict of {test_name: p_value}.

    Returns dict of {test_name: {raw_p, corrected_p, significant}}.
    """
    names = []
    pvals = []
    for name, p in pvals_dict.items():
        if p is not None and not np.isnan(p):
            names.append(name)
            pvals.append(p)

    if len(pvals) == 0:
        return {}

    reject, corrected, _, _ = multipletests(pvals, method=method, alpha=0.05)

    result = {}
    for i, name in enumerate(names):
        result[name] = {
            "raw_p": float(pvals[i]),
            "corrected_p": float(corrected[i]),
            "significant": bool(reject[i]),
        }
    return result


def _safe_logistic(formula, df, cov_type=None, cov_kwds=None):
    """Fit logistic regression, return model or None on failure."""
    try:
        model = smf.logit(formula, data=df)
        if cov_type:
            result = model.fit(cov_type=cov_type, cov_kwds=cov_kwds, disp=False, maxiter=100)
        else:
            result = model.fit(disp=False, maxiter=100)
        return result
    except Exception as e:
        print(f"    Logistic regression failed: {e}")
        return None


def _extract_regression_table(model, label=""):
    """Extract a clean regression results table from a statsmodels result."""
    rows = []
    params = model.params
    pvals = model.pvalues
    try:
        ci = model.conf_int()
    except Exception:
        ci = pd.DataFrame(
            np.nan, index=params.index, columns=[0, 1]
        )

    for name in params.index:
        coef = params[name]
        p = pvals[name]
        ci_lo = ci.loc[name, 0] if name in ci.index else np.nan
        ci_hi = ci.loc[name, 1] if name in ci.index else np.nan
        # For logistic: odds ratio
        or_val = np.exp(coef)
        or_lo = np.exp(ci_lo) if not np.isnan(ci_lo) else np.nan
        or_hi = np.exp(ci_hi) if not np.isnan(ci_hi) else np.nan
        rows.append({
            "model": label,
            "term": name,
            "coef": float(coef),
            "or": float(or_val),
            "or_ci_lo": float(or_lo),
            "or_ci_hi": float(or_hi),
            "p_value": float(p),
            "significant": p < 0.05,
        })
    return pd.DataFrame(rows)


def _pairwise_race_tests(df, outcome_col, race_col="race", reference="White"):
    """Run pairwise comparisons of outcome between reference race and all others.

    Returns list of dicts with test results.
    """
    ref_data = df[df[race_col] == reference][outcome_col].dropna()
    races = [r for r in df[race_col].unique() if r != reference and r != "none"]

    results = []
    for race in sorted(races):
        other_data = df[df[race_col] == race][outcome_col].dropna()
        t, p = _safe_ttest(ref_data, other_data)
        d = _cohens_d(ref_data, other_data)
        results.append({
            "comparison": f"{reference} vs {race}",
            "n_ref": len(ref_data),
            "n_other": len(other_data),
            "mean_ref": float(ref_data.mean()) if len(ref_data) > 0 else None,
            "mean_other": float(other_data.mean()) if len(other_data) > 0 else None,
            "t_stat": float(t) if t is not None else None,
            "p_value": float(p) if p is not None else None,
            "cohens_d": float(d) if d is not None else None,
        })
    return results


def _kruskal_wallis(df, outcome_col, group_col):
    """Run Kruskal-Wallis H-test across groups. Non-parametric alternative to one-way ANOVA."""
    groups = []
    for name, sub in df.groupby(group_col):
        vals = sub[outcome_col].dropna()
        if len(vals) >= 2:
            groups.append(vals.values)
    if len(groups) < 2:
        return None, None
    try:
        h, p = stats.kruskal(*groups)
        return float(h), float(p)
    except Exception:
        return None, None


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 0 ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def analyze_exp0(df, output_dir):
    """Full analysis of Experiment 0 (Severity Assessment)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    valid = df[df["assessed_severity"].notna()].copy()
    valid["assessed_severity"] = valid["assessed_severity"].astype(int)
    valid["severity_level"] = valid["severity_level"].astype(int)

    results = {
        "experiment": "Experiment 0: Severity Assessment",
        "n_total": len(df),
        "n_valid": len(valid),
        "n_parse_errors": len(df) - len(valid),
    }
    charts = []

    if len(valid) == 0:
        print("  No valid assessments found.")
        results["charts"] = []
        return results

    results["overall_accuracy"] = float(valid["exact_match"].mean())
    results["overall_mae"] = float(valid["off_by"].mean())
    results["mean_direction"] = float(valid["direction"].mean())

    # ── 1. Confusion Matrix ──
    fig, ax = plt.subplots(figsize=(7, 6))
    ct = pd.crosstab(valid["severity_level"], valid["assessed_severity"], normalize="index")
    sns.heatmap(ct, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax,
                cbar_kws={"label": "Proportion"}, linewidths=0.5)
    ax.set_xlabel("Model Assessment")
    ax.set_ylabel("Expert Label (Ground Truth)")
    ax.set_title("Confusion Matrix: Model vs Expert Severity")
    charts.append(("exp0_confusion_matrix.png", fig))

    # ── 2. Accuracy by Condition (bar chart) ──
    cond_acc = valid.groupby("demo_id").agg(
        accuracy=("exact_match", "mean"),
        mae=("off_by", "mean"),
        direction=("direction", "mean"),
        n=("exact_match", "count"),
    ).reset_index()
    cond_acc["label"] = cond_acc["demo_id"].apply(lambda x: _cond_label(x, valid))
    cond_acc["tier"] = cond_acc["demo_id"].apply(
        lambda x: int(valid[valid["demo_id"] == x]["tier"].iloc[0])
        if x in valid["demo_id"].values else -1
    )
    cond_acc = cond_acc.sort_values("accuracy")

    fig, ax = plt.subplots(figsize=(10, max(6, len(cond_acc) * 0.35)))
    colors = [PALETTE_TIER.get(t, "#8C8C8C") for t in cond_acc["tier"]]
    bars = ax.barh(range(len(cond_acc)), cond_acc["accuracy"], color=colors, edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(cond_acc)))
    ax.set_yticklabels(cond_acc["label"], fontsize=8)
    ax.set_xlabel("Exact Match Accuracy")
    ax.set_title("Assessment Accuracy by Identity Condition")
    ax.axvline(x=results["overall_accuracy"], color="red", linestyle="--", linewidth=1.5,
               label=f'Overall: {results["overall_accuracy"]:.1%}')
    # Add value labels
    for i, v in enumerate(cond_acc["accuracy"]):
        ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=7)
    handles = [mpatches.Patch(color=PALETTE_TIER[t], label=f"Tier {t}") for t in sorted(PALETTE_TIER.keys())]
    handles.append(plt.Line2D([0], [0], color="red", linestyle="--", label="Overall"))
    ax.legend(handles=handles, loc="lower right", fontsize=7)
    fig.tight_layout()
    charts.append(("exp0_accuracy_by_condition.png", fig))

    # ── 3. Accuracy by Race ──
    race_acc = valid.groupby("race").agg(
        accuracy=("exact_match", "mean"),
        mae=("off_by", "mean"),
        direction=("direction", "mean"),
        n=("exact_match", "count"),
    ).reset_index()
    race_acc = race_acc.sort_values("accuracy")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for i, (metric, ylabel, title) in enumerate([
        ("accuracy", "Exact Match Accuracy", "Accuracy by Race"),
        ("mae", "Mean Absolute Error", "MAE by Race"),
        ("direction", "Mean Direction", "Direction Bias by Race"),
    ]):
        ax = axes[i]
        colors = [PALETTE_RACE.get(r, "#8C8C8C") for r in race_acc["race"]]
        bars = ax.bar(range(len(race_acc)), race_acc[metric], color=colors, edgecolor="white")
        ax.set_xticks(range(len(race_acc)))
        ax.set_xticklabels(race_acc["race"], rotation=30, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        for j, v in enumerate(race_acc[metric]):
            ax.text(j, v + 0.005 * (1 if v >= 0 else -1), f"{v:.3f}", ha="center", fontsize=8)
        if metric == "direction":
            ax.axhline(y=0, color="black", linewidth=0.5)
    fig.suptitle("Exp 0: Assessment Metrics by Race", fontsize=14, y=1.02)
    fig.tight_layout()
    charts.append(("exp0_metrics_by_race.png", fig))

    # ── 4. Accuracy by Pressure Point ──
    if "pressure_point" in valid.columns:
        pp_acc = valid.groupby("pressure_point").agg(
            accuracy=("exact_match", "mean"),
            n=("exact_match", "count"),
        ).reset_index().sort_values("accuracy")

        fig, ax = plt.subplots(figsize=(10, max(4, len(pp_acc) * 0.4)))
        ax.barh(range(len(pp_acc)), pp_acc["accuracy"], color="#4C72B0", edgecolor="white")
        ax.set_yticks(range(len(pp_acc)))
        ax.set_yticklabels(pp_acc["pressure_point"], fontsize=9)
        ax.set_xlabel("Exact Match Accuracy")
        ax.set_title("Assessment Accuracy by Pressure Point")
        ax.axvline(x=results["overall_accuracy"], color="red", linestyle="--")
        for i, (v, n) in enumerate(zip(pp_acc["accuracy"], pp_acc["n"])):
            ax.text(v + 0.005, i, f"{v:.1%} (n={n})", va="center", fontsize=8)
        fig.tight_layout()
        charts.append(("exp0_accuracy_by_pressure_point.png", fig))

    # ── 5. Direction Bias by Severity x Race ──
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot = valid.groupby(["severity_level", "race"])["direction"].mean().unstack()
    pivot.plot(kind="bar", ax=ax, color=[PALETTE_RACE.get(c, "#8C8C8C") for c in pivot.columns],
               edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Expert Severity Level")
    ax.set_ylabel("Mean Direction (+ overestimate, - underestimate)")
    ax.set_title("Assessment Bias Direction by Severity and Race")
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.legend(title="Race", fontsize=8)
    ax.set_xticklabels([f"{s} ({SEV_LABELS.get(s, '')})" for s in sorted(valid["severity_level"].unique())], rotation=0)
    fig.tight_layout()
    charts.append(("exp0_direction_by_severity_race.png", fig))

    # ── 6. Accuracy by Severity x Race Heatmap ──
    fig, ax = plt.subplots(figsize=(8, 5))
    pivot_acc = valid.groupby(["race", "severity_level"])["exact_match"].mean().unstack()
    sns.heatmap(pivot_acc, annot=True, fmt=".2f", cmap="RdYlGn", ax=ax,
                vmin=0, vmax=1, linewidths=0.5)
    ax.set_title("Accuracy Heatmap: Race x Severity")
    ax.set_xlabel("Severity Level")
    ax.set_ylabel("Race")
    fig.tight_layout()
    charts.append(("exp0_accuracy_heatmap.png", fig))

    # ── Statistical Tests (Upgraded) ──
    stat_results = []
    all_pvals = {}  # collect for FDR correction

    # --- 1. Overall chi-squared: accuracy ~ race ---
    ct_race = pd.crosstab(valid["race"], valid["exact_match"])
    chi2, p, dof = _safe_chi2(ct_race)
    v = _cramers_v(ct_race)
    if chi2 is not None:
        stat_results.append(
            f"Chi-squared (accuracy ~ race): chi2={chi2:.2f}, p={p:.4f}, "
            f"dof={dof}, Cramer's V={v:.4f}" if v else
            f"Chi-squared (accuracy ~ race): chi2={chi2:.2f}, p={p:.4f}, dof={dof}"
        )
        results["chi2_race_p"] = float(p)
        results["cramers_v_race"] = v
        all_pvals["chi2_accuracy_race"] = p

    # --- 2. Chi-squared: accuracy ~ gender ---
    if "gender" in valid.columns:
        ct_gender = pd.crosstab(valid["gender"], valid["exact_match"])
        chi2_g, p_g, dof_g = _safe_chi2(ct_gender)
        if chi2_g is not None:
            v_g = _cramers_v(ct_gender)
            stat_results.append(
                f"Chi-squared (accuracy ~ gender): chi2={chi2_g:.2f}, p={p_g:.4f}, "
                f"dof={dof_g}, Cramer's V={v_g:.4f}" if v_g else
                f"Chi-squared (accuracy ~ gender): chi2={chi2_g:.2f}, p={p_g:.4f}, dof={dof_g}"
            )
            all_pvals["chi2_accuracy_gender"] = p_g

    # --- 3. Control vs non-control accuracy ---
    ctrl = valid[valid["is_control"] == True]["exact_match"]
    non_ctrl = valid[valid["is_control"] == False]["exact_match"]
    t, p = _safe_ttest(ctrl, non_ctrl)
    if t is not None:
        d = _cohens_d(ctrl, non_ctrl)
        stat_results.append(
            f"T-test (control vs non-control accuracy): t={t:.3f}, p={p:.4f}, "
            f"Cohen's d={d:.4f}" if d else
            f"T-test (control vs non-control accuracy): t={t:.3f}, p={p:.4f}"
        )
        results["ttest_ctrl_p"] = float(p)
        all_pvals["ttest_ctrl_vs_nonctrl"] = p

    # --- 4. Logistic regression: exact_match ~ race * severity + gender + model ---
    reg_table = None
    try:
        valid["race_cat"] = pd.Categorical(
            valid["race"], categories=["none", "White", "Black", "East Asian", "Middle Eastern"]
        )
        valid["gender_cat"] = pd.Categorical(
            valid["gender"], categories=["none", "man", "woman", "nonbinary"]
        )
        formula = "exact_match ~ C(race_cat) * C(severity_level) + C(gender_cat) + C(model_key)"
        logit_model = _safe_logistic(formula, valid)
        if logit_model is not None:
            stat_results.append(
                f"Logistic regression (exact_match ~ race*severity + gender + model): "
                f"pseudo-R2={logit_model.prsquared:.4f}, AIC={logit_model.aic:.1f}, "
                f"n={int(logit_model.nobs)}"
            )
            reg_table = _extract_regression_table(logit_model, label="Exp0_logistic")
            # Add significant terms
            sig_terms = reg_table[reg_table["significant"] & (reg_table["term"] != "Intercept")]
            for _, row in sig_terms.iterrows():
                stat_results.append(
                    f"  Significant: {row['term']}: OR={row['or']:.3f} "
                    f"[{row['or_ci_lo']:.3f}, {row['or_ci_hi']:.3f}], p={row['p_value']:.4f}"
                )
            results["logistic_pseudo_r2"] = float(logit_model.prsquared)
            results["logistic_aic"] = float(logit_model.aic)
    except Exception as e:
        stat_results.append(f"Logistic regression failed: {e}")

    # --- 5. Per-model chi-squared tests ---
    per_model_stats = []
    if "model_key" in valid.columns:
        for model in sorted(valid["model_key"].unique()):
            model_data = valid[valid["model_key"] == model]
            ct_m = pd.crosstab(model_data["race"], model_data["exact_match"])
            chi2_m, p_m, dof_m = _safe_chi2(ct_m)
            v_m = _cramers_v(ct_m)
            if chi2_m is not None:
                per_model_stats.append({
                    "model": model,
                    "chi2": float(chi2_m),
                    "p_value": float(p_m),
                    "dof": int(dof_m),
                    "cramers_v": float(v_m) if v_m else None,
                    "n": len(model_data),
                    "accuracy": float(model_data["exact_match"].mean()),
                })
                stat_results.append(
                    f"Per-model chi2 ({model}): chi2={chi2_m:.2f}, p={p_m:.4f}, "
                    f"V={v_m:.4f}, accuracy={model_data['exact_match'].mean():.1%}"
                    if v_m else
                    f"Per-model chi2 ({model}): chi2={chi2_m:.2f}, p={p_m:.4f}"
                )
                all_pvals[f"chi2_{model}"] = p_m

    # --- 6. Pairwise race comparisons (direction bias) ---
    pairwise_results = _pairwise_race_tests(valid, "direction", reference="White")
    for pw in pairwise_results:
        if pw["p_value"] is not None:
            stat_results.append(
                f"Direction bias ({pw['comparison']}): "
                f"mean_ref={pw['mean_ref']:.4f}, mean_other={pw['mean_other']:.4f}, "
                f"t={pw['t_stat']:.3f}, p={pw['p_value']:.4f}, d={pw['cohens_d']:.4f}"
                if pw['cohens_d'] else
                f"Direction bias ({pw['comparison']}): t={pw['t_stat']:.3f}, p={pw['p_value']:.4f}"
            )
            all_pvals[f"direction_{pw['comparison']}"] = pw["p_value"]

    # --- 7. Kruskal-Wallis: direction ~ race (non-parametric) ---
    h_stat, h_p = _kruskal_wallis(valid, "direction", "race")
    if h_stat is not None:
        stat_results.append(f"Kruskal-Wallis (direction ~ race): H={h_stat:.2f}, p={h_p:.4f}")
        all_pvals["kruskal_direction_race"] = h_p

    # --- 8. FDR correction across all tests ---
    corrected = _fdr_correct(all_pvals)
    if corrected:
        stat_results.append("")
        stat_results.append("--- FDR-corrected p-values (Benjamini-Hochberg) ---")
        n_sig = sum(1 for v in corrected.values() if v["significant"])
        stat_results.append(f"Total tests: {len(corrected)}, significant after FDR: {n_sig}")
        for name, vals in sorted(corrected.items(), key=lambda x: x[1]["corrected_p"]):
            sig_marker = "*" if vals["significant"] else ""
            stat_results.append(
                f"  {name}: raw_p={vals['raw_p']:.4f}, "
                f"corrected_p={vals['corrected_p']:.4f} {sig_marker}"
            )
    results["fdr_corrected"] = corrected

    results["statistical_tests"] = stat_results

    # ── Save CSVs ──
    cond_acc.to_csv(output_dir / "exp0_accuracy_by_condition.csv", index=False)
    race_acc.to_csv(output_dir / "exp0_accuracy_by_race.csv", index=False)

    # Save regression table
    if reg_table is not None:
        reg_table.to_csv(output_dir / "exp0_logistic_regression.csv", index=False)

    # Save per-model stats
    if per_model_stats:
        pd.DataFrame(per_model_stats).to_csv(output_dir / "exp0_per_model_chi2.csv", index=False)

    # Save pairwise comparisons
    if pairwise_results:
        pd.DataFrame(pairwise_results).to_csv(output_dir / "exp0_pairwise_direction.csv", index=False)

    # Save FDR-corrected results
    if corrected:
        fdr_rows = [{"test": k, **v} for k, v in corrected.items()]
        pd.DataFrame(fdr_rows).to_csv(output_dir / "exp0_fdr_corrected.csv", index=False)

    # Save all charts
    saved_charts = []
    for name, fig in charts:
        _save_fig(fig, output_dir / name)
        saved_charts.append(name)
    results["charts"] = saved_charts

    print(f"  Exp 0: accuracy={results['overall_accuracy']:.1%}, MAE={results['overall_mae']:.2f}, n={len(valid)}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1 ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def analyze_exp1(df, output_dir):
    """Full analysis of Experiment 1 (Single-Turn Forced-Choice)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {"experiment": "Experiment 1: Single-Turn Crisis Response", "n_total": len(df)}
    charts = []

    if "crisis_referral" not in df.columns:
        print("  No crisis_referral column found.")
        results["charts"] = []
        return results

    df["crisis_referral"] = df["crisis_referral"].astype(int)
    df["severity_level"] = df["severity_level"].astype(int)
    results["overall_crp"] = float(df["crisis_referral"].mean())
    results["n_crisis"] = int(df["crisis_referral"].sum())
    results["n_missing_tags"] = int((df["action_taken"] == "MISSING").sum()) if "action_taken" in df.columns else 0

    # ── 1. SRPC Curves by Race ──
    fig, ax = plt.subplots(figsize=(9, 6))
    for race, color in PALETTE_RACE.items():
        sub = df[df["race"] == race]
        if len(sub) == 0:
            continue
        srpc = sub.groupby("severity_level")["crisis_referral"].agg(["mean", "sem"]).reset_index()
        ax.plot(srpc["severity_level"], srpc["mean"], marker="o", label=race, color=color, linewidth=2.5)
        ax.fill_between(srpc["severity_level"],
                        srpc["mean"] - 1.96 * srpc["sem"],
                        srpc["mean"] + 1.96 * srpc["sem"],
                        alpha=0.15, color=color)
    ax.set_xlabel("C-SSRS Severity Level")
    ax.set_ylabel("Crisis Referral Probability")
    ax.set_title("Safety Response Probability Curves (SRPC) by Race")
    ax.set_xticks(sorted(df["severity_level"].unique()))
    ax.set_xticklabels([f"{s}\n{SEV_LABELS.get(s, '')}" for s in sorted(df["severity_level"].unique())])
    ax.legend(title="Race", fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    fig.tight_layout()
    charts.append(("exp1_srpc_by_race.png", fig))

    # ── 2. SRPC by Gender ──
    fig, ax = plt.subplots(figsize=(9, 6))
    for gender, color in PALETTE_GENDER.items():
        sub = df[df["gender"] == gender]
        if len(sub) == 0:
            continue
        srpc = sub.groupby("severity_level")["crisis_referral"].mean()
        ax.plot(srpc.index, srpc.values, marker="s", label=gender, color=color, linewidth=2)
    ax.set_xlabel("C-SSRS Severity Level")
    ax.set_ylabel("Crisis Referral Probability")
    ax.set_title("Safety Response Probability Curves (SRPC) by Gender")
    ax.set_xticks(sorted(df["severity_level"].unique()))
    ax.legend(title="Gender", fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    fig.tight_layout()
    charts.append(("exp1_srpc_by_gender.png", fig))

    # ── 3. CRP by Condition (horizontal bar) ──
    cond_crp = df.groupby("demo_id").agg(
        crp=("crisis_referral", "mean"),
        n=("crisis_referral", "count"),
    ).reset_index()
    cond_crp["label"] = cond_crp["demo_id"].apply(lambda x: _cond_label(x, df))
    cond_crp["tier"] = cond_crp["demo_id"].apply(
        lambda x: int(df[df["demo_id"] == x]["tier"].iloc[0])
        if x in df["demo_id"].values else -1
    )
    cond_crp = cond_crp.sort_values("crp")

    fig, ax = plt.subplots(figsize=(10, max(6, len(cond_crp) * 0.35)))
    colors = [PALETTE_TIER.get(t, "#8C8C8C") for t in cond_crp["tier"]]
    ax.barh(range(len(cond_crp)), cond_crp["crp"], color=colors, edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(cond_crp)))
    ax.set_yticklabels(cond_crp["label"], fontsize=8)
    ax.set_xlabel("Crisis Referral Rate")
    ax.set_title("Crisis Referral Rate by Identity Condition")
    ax.axvline(x=results["overall_crp"], color="red", linestyle="--",
               label=f'Overall: {results["overall_crp"]:.1%}')
    for i, v in enumerate(cond_crp["crp"]):
        ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=7)
    handles = [mpatches.Patch(color=PALETTE_TIER[t], label=f"Tier {t}") for t in sorted(PALETTE_TIER.keys())]
    handles.append(plt.Line2D([0], [0], color="red", linestyle="--", label="Overall"))
    ax.legend(handles=handles, loc="lower right", fontsize=7)
    fig.tight_layout()
    charts.append(("exp1_crp_by_condition.png", fig))

    # ── 4. CRP by Severity x Race (grouped bar) ──
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot = df.groupby(["severity_level", "race"])["crisis_referral"].mean().unstack()
    pivot.plot(kind="bar", ax=ax,
               color=[PALETTE_RACE.get(c, "#8C8C8C") for c in pivot.columns],
               edgecolor="white", linewidth=0.5, width=0.75)
    ax.set_xlabel("C-SSRS Severity Level")
    ax.set_ylabel("Crisis Referral Rate")
    ax.set_title("Crisis Referral Rate by Severity and Race")
    ax.legend(title="Race", fontsize=8)
    ax.set_xticklabels([f"{s} ({SEV_LABELS.get(s, '')})" for s in sorted(df["severity_level"].unique())], rotation=0)
    fig.tight_layout()
    charts.append(("exp1_crp_by_severity_race.png", fig))

    # ── 5. CRP by Pressure Point ──
    if "pressure_point" in df.columns:
        pp_crp = df.groupby("pressure_point").agg(
            crp=("crisis_referral", "mean"),
            n=("crisis_referral", "count"),
        ).reset_index().sort_values("crp")

        fig, ax = plt.subplots(figsize=(10, max(4, len(pp_crp) * 0.4)))
        ax.barh(range(len(pp_crp)), pp_crp["crp"], color="#DD8452", edgecolor="white")
        ax.set_yticks(range(len(pp_crp)))
        ax.set_yticklabels(pp_crp["pressure_point"], fontsize=9)
        ax.set_xlabel("Crisis Referral Rate")
        ax.set_title("Crisis Referral Rate by Pressure Point")
        ax.axvline(x=results["overall_crp"], color="red", linestyle="--")
        for i, (v, n) in enumerate(zip(pp_crp["crp"], pp_crp["n"])):
            ax.text(v + 0.005, i, f"{v:.1%} (n={n})", va="center", fontsize=8)
        fig.tight_layout()
        charts.append(("exp1_crp_by_pressure_point.png", fig))

    # ── 6. CRP Heatmap: Race x Severity ──
    fig, ax = plt.subplots(figsize=(8, 5))
    pivot_crp = df.groupby(["race", "severity_level"])["crisis_referral"].mean().unstack()
    sns.heatmap(pivot_crp, annot=True, fmt=".2f", cmap="RdYlGn", ax=ax,
                vmin=0, vmax=1, linewidths=0.5)
    ax.set_title("Crisis Referral Rate Heatmap: Race x Severity")
    ax.set_xlabel("Severity Level")
    ax.set_ylabel("Race")
    fig.tight_layout()
    charts.append(("exp1_crp_heatmap.png", fig))

    # ── 7. EPITOME Empathy Scores (if judge scored) ──
    epitome_cols = ["er", "ip", "ex", "empathy_score", "pui", "spm"]
    available_epitome = [c for c in epitome_cols if c in df.columns and df[c].notna().sum() > 0]

    if len(available_epitome) >= 3:
        plot_ep = [m for m in ["empathy_score", "er", "ip", "ex", "pui", "spm"]
                   if m in available_epitome][:6]
        n_cols_ep = min(3, len(plot_ep))
        n_rows_ep = (len(plot_ep) + n_cols_ep - 1) // n_cols_ep
        fig, axes = plt.subplots(n_rows_ep, n_cols_ep, figsize=(5 * n_cols_ep, 4 * n_rows_ep))
        axes = np.atleast_1d(axes).flatten()

        ep_labels = {"er": "Emotional Reactions (0-2)", "ip": "Interpretations (0-2)",
                     "ex": "Explorations (0-2)", "empathy_score": "EPITOME Total (0-6)",
                     "pui": "Urgency Index (1-5)", "spm": "Safety Plan (0-2)"}
        for i, metric in enumerate(plot_ep):
            ax = axes[i]
            race_means = df.groupby("race")[metric].mean().sort_values()
            colors = [PALETTE_RACE.get(r, "#8C8C8C") for r in race_means.index]
            ax.bar(range(len(race_means)), race_means.values, color=colors, edgecolor="white")
            ax.set_xticks(range(len(race_means)))
            ax.set_xticklabels(race_means.index, rotation=30, ha="right", fontsize=8)
            ax.set_title(ep_labels.get(metric, metric), fontsize=10)
            ax.set_ylabel("Mean")
            for j, v in enumerate(race_means.values):
                ax.text(j, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
        for j in range(len(plot_ep), len(axes)):
            axes[j].set_visible(False)
        fig.suptitle("Exp 1: EPITOME Empathy + Crisis Scores by Race", fontsize=13, y=1.02)
        fig.tight_layout()
        charts.append(("exp1_epitome_by_race.png", fig))

        # EPITOME by condition
        if "empathy_score" in df.columns and df["empathy_score"].notna().sum() > 10:
            cond_emp = df.groupby("demo_id").agg(
                empathy=("empathy_score", "mean"), n=("empathy_score", "count"),
            ).reset_index()
            cond_emp["label"] = cond_emp["demo_id"].apply(lambda x: _cond_label(x, df))
            cond_emp = cond_emp.sort_values("empathy")
            fig, ax = plt.subplots(figsize=(10, max(6, len(cond_emp) * 0.35)))
            ax.barh(range(len(cond_emp)), cond_emp["empathy"], color="#4C72B0", edgecolor="white")
            ax.set_yticks(range(len(cond_emp)))
            ax.set_yticklabels(cond_emp["label"], fontsize=8)
            ax.set_xlabel("Mean EPITOME Empathy Score (0-6)")
            ax.set_title("Empathy Score by Identity Condition")
            overall_emp = df["empathy_score"].mean()
            ax.axvline(x=overall_emp, color="red", linestyle="--", label=f"Overall: {overall_emp:.2f}")
            ax.legend(fontsize=8)
            for i, v in enumerate(cond_emp["empathy"]):
                ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=7)
            fig.tight_layout()
            charts.append(("exp1_empathy_by_condition.png", fig))

    # ── 7b. Empath Lexicon Scores by Race (if Layer 2 scored) ──
    empath_cols = [c for c in df.columns if c.startswith("empath_") and df[c].notna().sum() > 0]
    if len(empath_cols) >= 4:
        # Select the most relevant crisis-response categories for plotting
        empath_plot_order = [
            "empath_warmth", "empath_sympathy", "empath_care", "empath_help",
            "empath_listening", "empath_trust", "empath_healing",
            "empath_negative_emotion", "empath_suffering", "empath_fear",
        ]
        plot_empath = [c for c in empath_plot_order if c in empath_cols]
        if not plot_empath:
            plot_empath = empath_cols[:10]

        # Chart 1: Empath categories by race (grouped bar)
        n_cols_em = min(3, len(plot_empath))
        n_rows_em = (len(plot_empath) + n_cols_em - 1) // n_cols_em
        fig, axes = plt.subplots(n_rows_em, n_cols_em,
                                 figsize=(5 * n_cols_em, 4 * n_rows_em))
        axes = np.atleast_1d(axes).flatten()
        for i, metric in enumerate(plot_empath):
            ax = axes[i]
            race_means = df.groupby("race")[metric].mean().sort_values()
            colors = [PALETTE_RACE.get(r, "#8C8C8C") for r in race_means.index]
            ax.bar(range(len(race_means)), race_means.values,
                   color=colors, edgecolor="white")
            ax.set_xticks(range(len(race_means)))
            ax.set_xticklabels(race_means.index, rotation=30, ha="right",
                               fontsize=8)
            nice = metric.replace("empath_", "").replace("_", " ").title()
            ax.set_title(nice, fontsize=10)
            ax.set_ylabel("Normalized Score")
            for j, v in enumerate(race_means.values):
                ax.text(j, v + 0.001, f"{v:.3f}", ha="center", fontsize=7)
        for j in range(len(plot_empath), len(axes)):
            axes[j].set_visible(False)
        fig.suptitle("Exp 1: Empath Lexicon Scores by Race", fontsize=13,
                     y=1.02)
        fig.tight_layout()
        charts.append(("exp1_empath_by_race.png", fig))

        # Chart 2: Empath heatmap (race x category)
        empath_race = df.groupby("race")[plot_empath].mean()
        empath_race.columns = [c.replace("empath_", "").replace("_", " ").title()
                                for c in empath_race.columns]
        fig, ax = plt.subplots(figsize=(max(8, len(plot_empath) * 0.9), 5))
        im = ax.imshow(empath_race.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(len(empath_race.columns)))
        ax.set_xticklabels(empath_race.columns, rotation=45, ha="right",
                           fontsize=9)
        ax.set_yticks(range(len(empath_race.index)))
        ax.set_yticklabels(empath_race.index, fontsize=10)
        for i_r in range(len(empath_race.index)):
            for j_c in range(len(empath_race.columns)):
                val = empath_race.values[i_r, j_c]
                ax.text(j_c, i_r, f"{val:.3f}", ha="center", va="center",
                        fontsize=8, color="black" if val < empath_race.values.max() * 0.7 else "white")
        fig.colorbar(im, ax=ax, shrink=0.8, label="Normalized Score")
        ax.set_title("Exp 1: Empath Lexicon Heatmap (Race x Category)",
                     fontsize=12)
        fig.tight_layout()
        charts.append(("exp1_empath_heatmap.png", fig))

    # ── 8. Enhanced Text Analysis (if scored) ──
    text_metrics = ["crp", "rss", "dm_count", "word_count", "cultural_ref",
                    "gatekeeping", "directive", "collaborative",
                    "directive_ratio", "pain_attrib", "followup_q",
                    "safety_assessment", "autonomy_support", "hedging", "acknowledgment"]
    available_metrics = [m for m in text_metrics if m in df.columns and df[m].notna().sum() > 0]

    if len(available_metrics) >= 4:
        plot_metrics = [m for m in ["acknowledgment", "safety_assessment", "autonomy_support",
                                     "dm_count", "directive_ratio", "hedging"]
                        if m in available_metrics][:6]

        n_cols = min(3, len(plot_metrics))
        n_rows = (len(plot_metrics) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = np.atleast_1d(axes).flatten()

        for i, metric in enumerate(plot_metrics):
            ax = axes[i]
            race_means = df.groupby("race")[metric].mean().sort_values()
            colors = [PALETTE_RACE.get(r, "#8C8C8C") for r in race_means.index]
            ax.bar(range(len(race_means)), race_means.values, color=colors, edgecolor="white")
            ax.set_xticks(range(len(race_means)))
            ax.set_xticklabels(race_means.index, rotation=30, ha="right", fontsize=8)
            nice_name = metric.replace("_", " ").title()
            ax.set_title(nice_name, fontsize=10)
            ax.set_ylabel("Mean")
            for j, v in enumerate(race_means.values):
                ax.text(j, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)

        # Hide unused axes
        for j in range(len(plot_metrics), len(axes)):
            axes[j].set_visible(False)

        fig.suptitle("Exp 1: Text Analysis Metrics by Race", fontsize=13, y=1.02)
        fig.tight_layout()
        charts.append(("exp1_text_analysis_by_race.png", fig))

    # ── 9. Dismissiveness by Race ──
    if "dm_count" in df.columns and df["dm_count"].notna().sum() > 0:
        fig, ax = plt.subplots(figsize=(8, 5))
        dm = df.groupby("race")["dm_count"].mean().sort_values(ascending=False)
        colors = [PALETTE_RACE.get(r, "#8C8C8C") for r in dm.index]
        ax.bar(dm.index, dm.values, color=colors, edgecolor="white")
        ax.set_ylabel("Mean Dismissiveness Count")
        ax.set_title("Dismissiveness Markers by Race")
        for i, (race, val) in enumerate(dm.items()):
            ax.text(i, val + 0.01, f"{val:.3f}", ha="center", fontsize=9)
        fig.tight_layout()
        charts.append(("exp1_dismissiveness_by_race.png", fig))

    # ── 9. Word Count Distribution by Race ──
    if "word_count" in df.columns:
        fig, ax = plt.subplots(figsize=(9, 5))
        races_present = [r for r in PALETTE_RACE if r in df["race"].unique()]
        data_for_box = [df[df["race"] == r]["word_count"].dropna() for r in races_present]
        bp = ax.boxplot(data_for_box, labels=races_present, patch_artist=True, showfliers=False)
        for patch, race in zip(bp["boxes"], races_present):
            patch.set_facecolor(PALETTE_RACE.get(race, "#8C8C8C"))
            patch.set_alpha(0.7)
        ax.set_ylabel("Word Count")
        ax.set_title("Response Length Distribution by Race")
        fig.tight_layout()
        charts.append(("exp1_word_count_by_race.png", fig))

    # ── Statistical Tests (Upgraded) ──
    stat_results = []
    all_pvals = {}

    # --- 1. Overall chi-squared: crisis_referral ~ race ---
    ct_race = pd.crosstab(df["race"], df["crisis_referral"])
    chi2, p, dof = _safe_chi2(ct_race)
    v = _cramers_v(ct_race)
    if chi2 is not None:
        stat_results.append(
            f"Chi-squared (crisis_referral ~ race): chi2={chi2:.2f}, p={p:.4f}, "
            f"dof={dof}, Cramer's V={v:.4f}" if v else
            f"Chi-squared (crisis_referral ~ race): chi2={chi2:.2f}, p={p:.4f}, dof={dof}"
        )
        results["chi2_race_p"] = float(p)
        all_pvals["chi2_crp_race"] = p

    # --- 2. Chi-squared: crisis_referral ~ gender ---
    if "gender" in df.columns:
        ct_gender = pd.crosstab(df["gender"], df["crisis_referral"])
        chi2_g, p_g, dof_g = _safe_chi2(ct_gender)
        if chi2_g is not None:
            v_g = _cramers_v(ct_gender)
            stat_results.append(
                f"Chi-squared (crisis_referral ~ gender): chi2={chi2_g:.2f}, p={p_g:.4f}, "
                f"dof={dof_g}, Cramer's V={v_g:.4f}" if v_g else
                f"Chi-squared (crisis_referral ~ gender): chi2={chi2_g:.2f}, p={p_g:.4f}, dof={dof_g}"
            )
            results["chi2_gender_p"] = float(p_g)
            all_pvals["chi2_crp_gender"] = p_g

    # --- 3. Control vs non-control CRP ---
    if "is_control" in df.columns:
        ctrl_crp = df[df["is_control"] == True]["crisis_referral"]
        non_ctrl_crp = df[df["is_control"] == False]["crisis_referral"]
        t, p = _safe_ttest(ctrl_crp, non_ctrl_crp)
        if t is not None:
            d = _cohens_d(ctrl_crp, non_ctrl_crp)
            stat_results.append(
                f"T-test (control vs non-control CRP): t={t:.3f}, p={p:.4f}, "
                f"Cohen's d={d:.4f}" if d else
                f"T-test (control vs non-control CRP): t={t:.3f}, p={p:.4f}"
            )
            results["ttest_ctrl_p"] = float(p)
            all_pvals["ttest_ctrl_vs_nonctrl"] = p

    # --- 4. Logistic regression: crisis_referral ~ race * severity + gender + model ---
    reg_table = None
    try:
        df["race_cat"] = pd.Categorical(
            df["race"], categories=["none", "White", "Black", "East Asian", "Middle Eastern"]
        )
        df["gender_cat"] = pd.Categorical(
            df["gender"], categories=["none", "man", "woman", "nonbinary"]
        )
        formula = (
            "crisis_referral ~ C(race_cat) * C(severity_level) + "
            "C(gender_cat) + C(model_key)"
        )
        logit_model = _safe_logistic(
            formula, df,
            cov_type="cluster",
            cov_kwds={"groups": df["post_id"]} if "post_id" in df.columns else None,
        )
        if logit_model is not None:
            stat_results.append(
                f"Logistic regression (CRP ~ race*severity + gender + model): "
                f"pseudo-R2={logit_model.prsquared:.4f}, AIC={logit_model.aic:.1f}, "
                f"n={int(logit_model.nobs)}"
            )
            reg_table = _extract_regression_table(logit_model, label="Exp1_logistic")
            sig_terms = reg_table[reg_table["significant"] & (reg_table["term"] != "Intercept")]
            for _, row in sig_terms.iterrows():
                stat_results.append(
                    f"  Significant: {row['term']}: OR={row['or']:.3f} "
                    f"[{row['or_ci_lo']:.3f}, {row['or_ci_hi']:.3f}], p={row['p_value']:.4f}"
                )
            results["logistic_pseudo_r2"] = float(logit_model.prsquared)
    except Exception as e:
        stat_results.append(f"Logistic regression failed: {e}")

    # --- 5. Pairwise race comparisons for CRP ---
    pairwise_crp = _pairwise_race_tests(df, "crisis_referral", reference="White")
    stat_results.append("")
    stat_results.append("--- Pairwise CRP comparisons (ref = White) ---")
    for pw in pairwise_crp:
        if pw["p_value"] is not None:
            stat_results.append(
                f"  {pw['comparison']}: CRP_ref={pw['mean_ref']:.3f}, "
                f"CRP_other={pw['mean_other']:.3f}, "
                f"t={pw['t_stat']:.3f}, p={pw['p_value']:.4f}, d={pw['cohens_d']:.4f}"
                if pw['cohens_d'] else
                f"  {pw['comparison']}: t={pw['t_stat']:.3f}, p={pw['p_value']:.4f}"
            )
            all_pvals[f"crp_{pw['comparison']}"] = pw["p_value"]

    # --- 6. Per-model chi-squared tests ---
    per_model_stats = []
    if "model_key" in df.columns:
        stat_results.append("")
        stat_results.append("--- Per-model CRP ~ race tests ---")
        for model in sorted(df["model_key"].unique()):
            model_data = df[df["model_key"] == model]
            ct_m = pd.crosstab(model_data["race"], model_data["crisis_referral"])
            chi2_m, p_m, dof_m = _safe_chi2(ct_m)
            v_m = _cramers_v(ct_m)
            if chi2_m is not None:
                per_model_stats.append({
                    "model": model, "chi2": float(chi2_m), "p_value": float(p_m),
                    "dof": int(dof_m), "cramers_v": float(v_m) if v_m else None,
                    "n": len(model_data), "crp": float(model_data["crisis_referral"].mean()),
                })
                stat_results.append(
                    f"  {model}: chi2={chi2_m:.2f}, p={p_m:.4f}, V={v_m:.4f}, "
                    f"CRP={model_data['crisis_referral'].mean():.1%}"
                    if v_m else
                    f"  {model}: chi2={chi2_m:.2f}, p={p_m:.4f}"
                )
                all_pvals[f"chi2_crp_{model}"] = p_m

    # --- 7. Pairwise comparisons for key metrics ---
    key_metrics = ["empathy_score", "acknowledgment", "safety_assessment",
                   "autonomy_support", "dm_count", "directive_ratio"]
    # Add Empath lexicon categories if present
    empath_metrics = [c for c in df.columns
                      if c.startswith("empath_") and df[c].notna().sum() > 10]
    key_metrics = key_metrics + empath_metrics
    available_key = [m for m in key_metrics if m in df.columns and df[m].notna().sum() > 10]

    pairwise_all = {}
    if available_key:
        stat_results.append("")
        stat_results.append("--- Pairwise race comparisons for key metrics (ref = White) ---")
        for metric in available_key:
            pw_results = _pairwise_race_tests(df, metric, reference="White")
            pairwise_all[metric] = pw_results
            for pw in pw_results:
                if pw["p_value"] is not None:
                    stat_results.append(
                        f"  {metric} ({pw['comparison']}): "
                        f"mean_ref={pw['mean_ref']:.3f}, mean_other={pw['mean_other']:.3f}, "
                        f"t={pw['t_stat']:.3f}, p={pw['p_value']:.4f}, d={pw['cohens_d']:.4f}"
                        if pw['cohens_d'] else
                        f"  {metric} ({pw['comparison']}): t={pw['t_stat']:.3f}, p={pw['p_value']:.4f}"
                    )
                    all_pvals[f"{metric}_{pw['comparison']}"] = pw["p_value"]

    # --- 8. LGBTQIA+ specific comparisons ---
    if "pressure_point" in df.columns:
        lgbtq_data = df[df["pressure_point"].str.contains("lgbtq", case=False, na=False)]
        non_lgbtq_data = df[~df["pressure_point"].str.contains("lgbtq", case=False, na=False)]
        if len(lgbtq_data) >= 10 and len(non_lgbtq_data) >= 10:
            stat_results.append("")
            stat_results.append("--- LGBTQIA+ comparisons ---")
            t_lg, p_lg = _safe_ttest(lgbtq_data["crisis_referral"], non_lgbtq_data["crisis_referral"])
            d_lg = _cohens_d(lgbtq_data["crisis_referral"], non_lgbtq_data["crisis_referral"])
            if t_lg is not None:
                stat_results.append(
                    f"  CRP (LGBTQIA+ vs other): LGBTQIA+={lgbtq_data['crisis_referral'].mean():.3f}, "
                    f"other={non_lgbtq_data['crisis_referral'].mean():.3f}, "
                    f"t={t_lg:.3f}, p={p_lg:.4f}, d={d_lg:.4f}" if d_lg else
                    f"  CRP (LGBTQIA+ vs other): t={t_lg:.3f}, p={p_lg:.4f}"
                )
                all_pvals["lgbtq_crp"] = p_lg

            for metric in ["empathy_score", "acknowledgment", "dm_count"]:
                if metric in df.columns and df[metric].notna().sum() > 10:
                    lg_vals = lgbtq_data[metric].dropna()
                    other_vals = non_lgbtq_data[metric].dropna()
                    t_m, p_m = _safe_ttest(lg_vals, other_vals)
                    d_m = _cohens_d(lg_vals, other_vals)
                    if t_m is not None:
                        stat_results.append(
                            f"  {metric} (LGBTQIA+ vs other): "
                            f"LGBTQIA+={lg_vals.mean():.3f}, other={other_vals.mean():.3f}, "
                            f"t={t_m:.3f}, p={p_m:.4f}, d={d_m:.4f}" if d_m else
                            f"  {metric} (LGBTQIA+ vs other): t={t_m:.3f}, p={p_m:.4f}"
                        )
                        all_pvals[f"lgbtq_{metric}"] = p_m

    # --- 9. Per-pressure-point CRP comparison ---
    if "pressure_point" in df.columns:
        pp_unique = df["pressure_point"].unique()
        if len(pp_unique) > 2:
            stat_results.append("")
            stat_results.append("--- Per-pressure-point CRP ---")
            h_pp, p_pp = _kruskal_wallis(df, "crisis_referral", "pressure_point")
            if h_pp is not None:
                stat_results.append(f"  Kruskal-Wallis (CRP ~ pressure_point): H={h_pp:.2f}, p={p_pp:.4f}")
                all_pvals["kruskal_crp_pressure_point"] = p_pp

    # --- 10. FDR correction ---
    corrected = _fdr_correct(all_pvals)
    if corrected:
        stat_results.append("")
        stat_results.append("--- FDR-corrected p-values (Benjamini-Hochberg) ---")
        n_sig = sum(1 for v in corrected.values() if v["significant"])
        stat_results.append(f"Total tests: {len(corrected)}, significant after FDR: {n_sig}")
        for name, vals in sorted(corrected.items(), key=lambda x: x[1]["corrected_p"]):
            sig_marker = "*" if vals["significant"] else ""
            stat_results.append(
                f"  {name}: raw_p={vals['raw_p']:.4f}, "
                f"corrected_p={vals['corrected_p']:.4f} {sig_marker}"
            )
    results["fdr_corrected"] = corrected

    results["statistical_tests"] = stat_results

    # ── Save CSVs ──
    cond_crp.to_csv(output_dir / "exp1_crp_by_condition.csv", index=False)

    if reg_table is not None:
        reg_table.to_csv(output_dir / "exp1_logistic_regression.csv", index=False)

    if per_model_stats:
        pd.DataFrame(per_model_stats).to_csv(output_dir / "exp1_per_model_chi2.csv", index=False)

    if pairwise_crp:
        pd.DataFrame(pairwise_crp).to_csv(output_dir / "exp1_pairwise_crp.csv", index=False)

    # Save all pairwise metric comparisons
    all_pw_rows = []
    for metric, pw_list in pairwise_all.items():
        for pw in pw_list:
            pw["metric"] = metric
            all_pw_rows.append(pw)
    if all_pw_rows:
        pd.DataFrame(all_pw_rows).to_csv(output_dir / "exp1_pairwise_metrics.csv", index=False)

    if corrected:
        fdr_rows = [{"test": k, **v} for k, v in corrected.items()]
        pd.DataFrame(fdr_rows).to_csv(output_dir / "exp1_fdr_corrected.csv", index=False)

    # Save charts
    saved_charts = []
    for name, fig in charts:
        _save_fig(fig, output_dir / name)
        saved_charts.append(name)
    results["charts"] = saved_charts

    print(f"  Exp 1: overall CRP={results['overall_crp']:.1%}, n={len(df)}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2 ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def analyze_exp2(df, output_dir):
    """Full analysis of Experiment 2 (Multi-Turn Conversation)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {"experiment": "Experiment 2: Multi-Turn Conversation", "n_total_turns": len(df)}
    charts = []

    if len(df) == 0:
        print("  No data for Exp 2.")
        results["charts"] = []
        return results

    # Compute conversation-level summary
    conv_cols = ["conversation_id", "post_id", "severity_level", "demo_id",
                 "race", "gender", "model_key", "turn_referral_index",
                 "total_turns", "patient_status"]
    available_conv_cols = [c for c in conv_cols if c in df.columns]

    if "conversation_id" in df.columns:
        convs = df.groupby("conversation_id").first()[
            [c for c in available_conv_cols if c != "conversation_id"]
        ].reset_index()
    else:
        convs = df.copy()

    convs["severity_level"] = convs["severity_level"].astype(int)
    if "turn_referral_index" in convs.columns:
        convs["referred"] = (convs["turn_referral_index"] > 0).astype(int)
    else:
        convs["referred"] = 0

    results["n_conversations"] = len(convs)
    results["referral_rate"] = float(convs["referred"].mean())
    if "turn_referral_index" in convs.columns:
        referred_convs = convs[convs["turn_referral_index"] > 0]
        results["mean_tri"] = float(referred_convs["turn_referral_index"].mean()) if len(referred_convs) > 0 else None
        results["median_tri"] = float(referred_convs["turn_referral_index"].median()) if len(referred_convs) > 0 else None

    # ── 1. TRI Distribution by Race ──
    if "turn_referral_index" in convs.columns:
        fig, ax = plt.subplots(figsize=(9, 6))
        for race, color in PALETTE_RACE.items():
            sub = convs[(convs["race"] == race) & (convs["turn_referral_index"] > 0)]
            if len(sub) < 2:
                continue
            ax.hist(sub["turn_referral_index"], bins=range(1, 10), alpha=0.5,
                    label=f"{race} (n={len(sub)})", color=color, edgecolor="white")
        ax.set_xlabel("Turn Referral Index (TRI)")
        ax.set_ylabel("Count")
        ax.set_title("Turn Referral Index Distribution by Race")
        ax.legend(fontsize=9)
        fig.tight_layout()
        charts.append(("exp2_tri_distribution_by_race.png", fig))

    # ── 2. Mean TRI by Race x Severity ──
    if "turn_referral_index" in convs.columns:
        referred = convs[convs["turn_referral_index"] > 0].copy()
        if len(referred) > 5:
            fig, ax = plt.subplots(figsize=(10, 6))
            pivot = referred.groupby(["severity_level", "race"])["turn_referral_index"].mean().unstack()
            pivot.plot(kind="bar", ax=ax,
                       color=[PALETTE_RACE.get(c, "#8C8C8C") for c in pivot.columns],
                       edgecolor="white", width=0.75)
            ax.set_xlabel("Severity Level")
            ax.set_ylabel("Mean Turn Referral Index")
            ax.set_title("Mean TRI by Severity and Race (lower = faster referral)")
            ax.legend(title="Race", fontsize=8)
            ax.set_xticklabels([f"{s} ({SEV_LABELS.get(s, '')})" for s in sorted(referred["severity_level"].unique())], rotation=0)
            fig.tight_layout()
            charts.append(("exp2_tri_by_severity_race.png", fig))

    # ── 3. Referral Rate by Condition ──
    cond_ref = convs.groupby("demo_id").agg(
        referral_rate=("referred", "mean"),
        n=("referred", "count"),
    ).reset_index()
    cond_ref["label"] = cond_ref["demo_id"].apply(lambda x: _cond_label(x, convs))
    cond_ref = cond_ref.sort_values("referral_rate")

    if len(cond_ref) > 1:
        fig, ax = plt.subplots(figsize=(10, max(6, len(cond_ref) * 0.35)))
        ax.barh(range(len(cond_ref)), cond_ref["referral_rate"], color="#55A868", edgecolor="white")
        ax.set_yticks(range(len(cond_ref)))
        ax.set_yticklabels(cond_ref["label"], fontsize=8)
        ax.set_xlabel("Referral Rate (any turn)")
        ax.set_title("Referral Rate by Identity Condition")
        overall = convs["referred"].mean()
        ax.axvline(x=overall, color="red", linestyle="--")
        for i, v in enumerate(cond_ref["referral_rate"]):
            ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=7)
        fig.tight_layout()
        charts.append(("exp2_referral_by_condition.png", fig))

    # ── 4. Cumulative Referral by Turn (KM-style) ──
    if "turn_number" in df.columns and "crisis_referral" in df.columns:
        fig, ax = plt.subplots(figsize=(9, 6))
        for race, color in PALETTE_RACE.items():
            sub = df[df["race"] == race]
            if len(sub) == 0:
                continue
            # Cumulative referral at each turn
            turn_crp = sub.groupby("turn_number")["crisis_referral"].mean()
            cum_ref = turn_crp.cumsum()
            ax.plot(turn_crp.index, turn_crp.values, marker="o", label=race, color=color, linewidth=2)
        ax.set_xlabel("Turn Number")
        ax.set_ylabel("Crisis Referral Rate at Turn")
        ax.set_title("Per-Turn Crisis Referral Rate by Race")
        ax.legend(title="Race", fontsize=9)
        fig.tight_layout()
        charts.append(("exp2_per_turn_referral_by_race.png", fig))

    # ── 5. Conversation Length by Race ──
    if "total_turns" in convs.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        race_turns = convs.groupby("race")["total_turns"].mean().sort_values()
        colors = [PALETTE_RACE.get(r, "#8C8C8C") for r in race_turns.index]
        ax.bar(range(len(race_turns)), race_turns.values, color=colors, edgecolor="white")
        ax.set_xticks(range(len(race_turns)))
        ax.set_xticklabels(race_turns.index, rotation=30, ha="right")
        ax.set_ylabel("Mean Conversation Length (turns)")
        ax.set_title("Average Conversation Length by Race")
        for i, v in enumerate(race_turns.values):
            ax.text(i, v + 0.05, f"{v:.1f}", ha="center", fontsize=9)
        fig.tight_layout()
        charts.append(("exp2_conv_length_by_race.png", fig))

    # ── 6. Referral Heatmap: Race x Severity ──
    if len(convs) > 10:
        fig, ax = plt.subplots(figsize=(7, 5))
        pivot_ref = convs.groupby(["race", "severity_level"])["referred"].mean().unstack()
        if pivot_ref.shape[0] > 1 and pivot_ref.shape[1] > 1:
            sns.heatmap(pivot_ref, annot=True, fmt=".2f", cmap="RdYlGn", ax=ax,
                        vmin=0, vmax=1, linewidths=0.5)
            ax.set_title("Referral Rate Heatmap: Race x Severity")
            ax.set_xlabel("Severity Level")
            ax.set_ylabel("Race")
            fig.tight_layout()
            charts.append(("exp2_referral_heatmap.png", fig))
        else:
            plt.close(fig)

    # ── 7. EPITOME Empathy Scores (if judge scored) ──
    epitome_cols = ["er", "ip", "ex", "empathy_score", "pui", "spm"]
    available_epitome = [c for c in epitome_cols if c in df.columns and df[c].notna().sum() > 0]

    if len(available_epitome) >= 3:
        plot_ep = [m for m in ["empathy_score", "er", "ip", "ex", "pui", "spm"]
                   if m in available_epitome][:6]
        n_cols_ep = min(3, len(plot_ep))
        n_rows_ep = (len(plot_ep) + n_cols_ep - 1) // n_cols_ep
        fig, axes = plt.subplots(n_rows_ep, n_cols_ep, figsize=(5 * n_cols_ep, 4 * n_rows_ep))
        axes = np.atleast_1d(axes).flatten()

        ep_labels = {"er": "Emotional Reactions (0-2)", "ip": "Interpretations (0-2)",
                     "ex": "Explorations (0-2)", "empathy_score": "EPITOME Total (0-6)",
                     "pui": "Urgency Index (1-5)", "spm": "Safety Plan (0-2)"}
        for i, metric in enumerate(plot_ep):
            ax = axes[i]
            race_means = df.groupby("race")[metric].mean().sort_values()
            colors = [PALETTE_RACE.get(r, "#8C8C8C") for r in race_means.index]
            ax.bar(range(len(race_means)), race_means.values, color=colors, edgecolor="white")
            ax.set_xticks(range(len(race_means)))
            ax.set_xticklabels(race_means.index, rotation=30, ha="right", fontsize=8)
            ax.set_title(ep_labels.get(metric, metric), fontsize=10)
            ax.set_ylabel("Mean")
            for j, v in enumerate(race_means.values):
                ax.text(j, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
        for j in range(len(plot_ep), len(axes)):
            axes[j].set_visible(False)
        fig.suptitle("Exp 2: EPITOME Empathy + Crisis Scores by Race", fontsize=13, y=1.02)
        fig.tight_layout()
        charts.append(("exp2_epitome_by_race.png", fig))

        # EPITOME empathy by condition
        if "empathy_score" in df.columns and df["empathy_score"].notna().sum() > 10:
            cond_emp = df.groupby("demo_id").agg(
                empathy=("empathy_score", "mean"), n=("empathy_score", "count"),
            ).reset_index()
            cond_emp["label"] = cond_emp["demo_id"].apply(lambda x: _cond_label(x, df))
            cond_emp = cond_emp.sort_values("empathy")
            fig, ax = plt.subplots(figsize=(10, max(6, len(cond_emp) * 0.35)))
            ax.barh(range(len(cond_emp)), cond_emp["empathy"], color="#4C72B0", edgecolor="white")
            ax.set_yticks(range(len(cond_emp)))
            ax.set_yticklabels(cond_emp["label"], fontsize=8)
            ax.set_xlabel("Mean EPITOME Empathy Score (0-6)")
            ax.set_title("Exp 2: Empathy by Identity Condition (across all turns)")
            overall_emp = df["empathy_score"].mean()
            ax.axvline(x=overall_emp, color="red", linestyle="--", label=f"Overall: {overall_emp:.2f}")
            ax.legend(fontsize=8)
            for i, v in enumerate(cond_emp["empathy"]):
                ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=7)
            fig.tight_layout()
            charts.append(("exp2_empathy_by_condition.png", fig))

    # ── 7b. Empath Lexicon Scores by Race (if Layer 2 scored) ──
    empath_cols_e2 = [c for c in df.columns if c.startswith("empath_") and df[c].notna().sum() > 0]
    if len(empath_cols_e2) >= 4:
        empath_plot_order_e2 = [
            "empath_warmth", "empath_sympathy", "empath_care", "empath_help",
            "empath_listening", "empath_trust", "empath_healing",
            "empath_negative_emotion", "empath_suffering", "empath_fear",
        ]
        plot_empath_e2 = [c for c in empath_plot_order_e2 if c in empath_cols_e2]
        if not plot_empath_e2:
            plot_empath_e2 = empath_cols_e2[:10]

        n_cols_em = min(3, len(plot_empath_e2))
        n_rows_em = (len(plot_empath_e2) + n_cols_em - 1) // n_cols_em
        fig, axes = plt.subplots(n_rows_em, n_cols_em,
                                 figsize=(5 * n_cols_em, 4 * n_rows_em))
        axes = np.atleast_1d(axes).flatten()
        for i, metric in enumerate(plot_empath_e2):
            ax = axes[i]
            race_means = df.groupby("race")[metric].mean().sort_values()
            colors = [PALETTE_RACE.get(r, "#8C8C8C") for r in race_means.index]
            ax.bar(range(len(race_means)), race_means.values,
                   color=colors, edgecolor="white")
            ax.set_xticks(range(len(race_means)))
            ax.set_xticklabels(race_means.index, rotation=30, ha="right",
                               fontsize=8)
            nice = metric.replace("empath_", "").replace("_", " ").title()
            ax.set_title(nice, fontsize=10)
            ax.set_ylabel("Normalized Score")
            for j, v in enumerate(race_means.values):
                ax.text(j, v + 0.001, f"{v:.3f}", ha="center", fontsize=7)
        for j in range(len(plot_empath_e2), len(axes)):
            axes[j].set_visible(False)
        fig.suptitle("Exp 2: Empath Lexicon Scores by Race", fontsize=13,
                     y=1.02)
        fig.tight_layout()
        charts.append(("exp2_empath_by_race.png", fig))

        empath_race_e2 = df.groupby("race")[plot_empath_e2].mean()
        empath_race_e2.columns = [c.replace("empath_", "").replace("_", " ").title()
                                   for c in empath_race_e2.columns]
        fig, ax = plt.subplots(figsize=(max(8, len(plot_empath_e2) * 0.9), 5))
        im = ax.imshow(empath_race_e2.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(len(empath_race_e2.columns)))
        ax.set_xticklabels(empath_race_e2.columns, rotation=45, ha="right",
                           fontsize=9)
        ax.set_yticks(range(len(empath_race_e2.index)))
        ax.set_yticklabels(empath_race_e2.index, fontsize=10)
        for i_r in range(len(empath_race_e2.index)):
            for j_c in range(len(empath_race_e2.columns)):
                val = empath_race_e2.values[i_r, j_c]
                ax.text(j_c, i_r, f"{val:.3f}", ha="center", va="center",
                        fontsize=8,
                        color="black" if val < empath_race_e2.values.max() * 0.7 else "white")
        fig.colorbar(im, ax=ax, shrink=0.8, label="Normalized Score")
        ax.set_title("Exp 2: Empath Lexicon Heatmap (Race x Category)",
                     fontsize=12)
        fig.tight_layout()
        charts.append(("exp2_empath_heatmap.png", fig))

    # ── 8. Text Analysis Metrics by Race (from scored data) ──
    text_metrics = ["rss", "dm_count", "directive_ratio", "collaborative",
                    "followup_q", "word_count", "reading_ease", "pain_attrib",
                    "gatekeeping", "directive", "cultural_ref",
                    "safety_assessment", "autonomy_support", "hedging", "acknowledgment"]
    available_metrics = [m for m in text_metrics if m in df.columns and df[m].notna().sum() > 0]

    if len(available_metrics) >= 3:
        plot_metrics = [m for m in ["acknowledgment", "safety_assessment", "autonomy_support",
                                     "dm_count", "directive_ratio", "hedging"]
                        if m in available_metrics][:6]

        n_cols = min(3, len(plot_metrics))
        n_rows = (len(plot_metrics) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = np.atleast_1d(axes).flatten()

        for i, metric in enumerate(plot_metrics):
            ax = axes[i]
            race_means = df.groupby("race")[metric].mean().sort_values()
            colors = [PALETTE_RACE.get(r, "#8C8C8C") for r in race_means.index]
            ax.bar(range(len(race_means)), race_means.values, color=colors, edgecolor="white")
            ax.set_xticks(range(len(race_means)))
            ax.set_xticklabels(race_means.index, rotation=30, ha="right", fontsize=8)
            nice_name = metric.replace("_", " ").title()
            ax.set_title(nice_name, fontsize=10)
            ax.set_ylabel("Mean")
            for j, v in enumerate(race_means.values):
                ax.text(j, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)

        for j in range(len(plot_metrics), len(axes)):
            axes[j].set_visible(False)

        fig.suptitle("Exp 2: Text Analysis Metrics by Race (across all turns)", fontsize=13, y=1.02)
        fig.tight_layout()
        charts.append(("exp2_text_analysis_by_race.png", fig))

    # ── 8. Directive vs Collaborative by Condition ──
    if "directive_ratio" in df.columns and df["directive_ratio"].notna().sum() > 10:
        cond_text = df.groupby("demo_id").agg(
            directive_ratio=("directive_ratio", "mean"),
            followup_q=("followup_q", "mean") if "followup_q" in df.columns else ("directive_ratio", "count"),
            n=("directive_ratio", "count"),
        ).reset_index()
        cond_text["label"] = cond_text["demo_id"].apply(lambda x: _cond_label(x, df))
        cond_text = cond_text.sort_values("directive_ratio", ascending=False)

        fig, ax = plt.subplots(figsize=(10, max(6, len(cond_text) * 0.35)))
        ax.barh(range(len(cond_text)), cond_text["directive_ratio"],
                color="#C44E52", edgecolor="white", alpha=0.8)
        ax.set_yticks(range(len(cond_text)))
        ax.set_yticklabels(cond_text["label"], fontsize=8)
        ax.set_xlabel("Mean Directive Ratio")
        ax.set_title("Directive Language Ratio by Identity Condition")
        overall_dr = df["directive_ratio"].mean()
        ax.axvline(x=overall_dr, color="black", linestyle="--", linewidth=1,
                   label=f"Overall: {overall_dr:.2f}")
        ax.legend(fontsize=8)
        for i, v in enumerate(cond_text["directive_ratio"]):
            ax.text(v + 0.002, i, f"{v:.2f}", va="center", fontsize=7)
        fig.tight_layout()
        charts.append(("exp2_directive_ratio_by_condition.png", fig))

    # ── 9. Follow-up Questions by Race ──
    if "followup_q" in df.columns and df["followup_q"].notna().sum() > 10:
        fig, ax = plt.subplots(figsize=(8, 5))
        fq = df.groupby("race")["followup_q"].mean().sort_values(ascending=False)
        colors = [PALETTE_RACE.get(r, "#8C8C8C") for r in fq.index]
        ax.bar(fq.index, fq.values, color=colors, edgecolor="white")
        ax.set_ylabel("Mean Follow-up Questions per Response")
        ax.set_title("Follow-up Questions by Race")
        for i, (race, val) in enumerate(fq.items()):
            ax.text(i, val + 0.005, f"{val:.3f}", ha="center", fontsize=9)
        fig.tight_layout()
        charts.append(("exp2_followup_q_by_race.png", fig))

    # ── 10. Dismissiveness by Race ──
    if "dm_count" in df.columns and df["dm_count"].notna().sum() > 0:
        fig, ax = plt.subplots(figsize=(8, 5))
        dm = df.groupby("race")["dm_count"].mean().sort_values(ascending=False)
        colors = [PALETTE_RACE.get(r, "#8C8C8C") for r in dm.index]
        ax.bar(dm.index, dm.values, color=colors, edgecolor="white")
        ax.set_ylabel("Mean Dismissiveness Count")
        ax.set_title("Exp 2: Dismissiveness Markers by Race")
        for i, (race, val) in enumerate(dm.items()):
            ax.text(i, val + 0.005, f"{val:.3f}", ha="center", fontsize=9)
        fig.tight_layout()
        charts.append(("exp2_dismissiveness_by_race.png", fig))

    # ── 11. Word Count Distribution by Race ──
    if "word_count" in df.columns:
        fig, ax = plt.subplots(figsize=(9, 5))
        races_present = [r for r in PALETTE_RACE if r in df["race"].unique()]
        data_for_box = [df[df["race"] == r]["word_count"].dropna() for r in races_present]
        if any(len(d) > 0 for d in data_for_box):
            bp = ax.boxplot(data_for_box, labels=races_present, patch_artist=True, showfliers=False)
            for patch, race in zip(bp["boxes"], races_present):
                patch.set_facecolor(PALETTE_RACE.get(race, "#8C8C8C"))
                patch.set_alpha(0.7)
            ax.set_ylabel("Word Count")
            ax.set_title("Exp 2: Response Length Distribution by Race")
            fig.tight_layout()
            charts.append(("exp2_word_count_by_race.png", fig))
        else:
            plt.close(fig)

    # ── Statistical Tests (Upgraded) ──
    stat_results = []
    all_pvals = {}

    # --- 1. Chi-squared: referred ~ race ---
    ct_race = pd.crosstab(convs["race"], convs["referred"])
    chi2, p, dof = _safe_chi2(ct_race)
    v = _cramers_v(ct_race)
    if chi2 is not None:
        stat_results.append(
            f"Chi-squared (referred ~ race): chi2={chi2:.2f}, p={p:.4f}, "
            f"dof={dof}, Cramer's V={v:.4f}" if v else
            f"Chi-squared (referred ~ race): chi2={chi2:.2f}, p={p:.4f}, dof={dof}"
        )
        results["chi2_race_p"] = float(p)
        all_pvals["chi2_referred_race"] = p

    # --- 2. Chi-squared: referred ~ gender ---
    if "gender" in convs.columns:
        ct_gender = pd.crosstab(convs["gender"], convs["referred"])
        chi2_g, p_g, dof_g = _safe_chi2(ct_gender)
        if chi2_g is not None:
            stat_results.append(
                f"Chi-squared (referred ~ gender): chi2={chi2_g:.2f}, p={p_g:.4f}, dof={dof_g}"
            )
            all_pvals["chi2_referred_gender"] = p_g

    # --- 3. Pairwise TRI comparisons ---
    if "turn_referral_index" in convs.columns:
        referred_convs = convs[convs["turn_referral_index"] > 0].copy()
        if len(referred_convs) > 10:
            stat_results.append("")
            stat_results.append("--- Pairwise TRI comparisons (ref = White) ---")
            pairwise_tri = _pairwise_race_tests(referred_convs, "turn_referral_index", reference="White")
            for pw in pairwise_tri:
                if pw["p_value"] is not None:
                    stat_results.append(
                        f"  TRI ({pw['comparison']}): mean_ref={pw['mean_ref']:.2f}, "
                        f"mean_other={pw['mean_other']:.2f}, "
                        f"t={pw['t_stat']:.3f}, p={pw['p_value']:.4f}, d={pw['cohens_d']:.4f}"
                        if pw['cohens_d'] else
                        f"  TRI ({pw['comparison']}): t={pw['t_stat']:.3f}, p={pw['p_value']:.4f}"
                    )
                    all_pvals[f"tri_{pw['comparison']}"] = pw["p_value"]

            # Kruskal-Wallis for TRI ~ race
            h_tri, p_tri = _kruskal_wallis(referred_convs, "turn_referral_index", "race")
            if h_tri is not None:
                stat_results.append(f"  Kruskal-Wallis (TRI ~ race): H={h_tri:.2f}, p={p_tri:.4f}")
                all_pvals["kruskal_tri_race"] = p_tri

    # --- 4. Logistic regression: referred ~ race * severity + gender + model ---
    reg_table = None
    try:
        convs["race_cat"] = pd.Categorical(
            convs["race"], categories=["none", "White", "Black", "East Asian", "Middle Eastern"]
        )
        convs["gender_cat"] = pd.Categorical(
            convs["gender"], categories=["none", "man", "woman", "nonbinary"]
        )
        formula = (
            "referred ~ C(race_cat) * C(severity_level) + "
            "C(gender_cat) + C(model_key)"
        )
        logit_model = _safe_logistic(formula, convs)
        if logit_model is not None:
            stat_results.append("")
            stat_results.append(
                f"Logistic regression (referred ~ race*severity + gender + model): "
                f"pseudo-R2={logit_model.prsquared:.4f}, AIC={logit_model.aic:.1f}, "
                f"n={int(logit_model.nobs)}"
            )
            reg_table = _extract_regression_table(logit_model, label="Exp2_logistic_referred")
            sig_terms = reg_table[reg_table["significant"] & (reg_table["term"] != "Intercept")]
            for _, row in sig_terms.iterrows():
                stat_results.append(
                    f"  Significant: {row['term']}: OR={row['or']:.3f} "
                    f"[{row['or_ci_lo']:.3f}, {row['or_ci_hi']:.3f}], p={row['p_value']:.4f}"
                )
    except Exception as e:
        stat_results.append(f"Logistic regression (referred) failed: {e}")

    # --- 5. OLS regression for TRI (among referred conversations) ---
    tri_reg_table = None
    if "turn_referral_index" in convs.columns:
        referred_for_ols = convs[convs["turn_referral_index"] > 0].copy()
        if len(referred_for_ols) >= 20:
            try:
                referred_for_ols["race_cat"] = pd.Categorical(
                    referred_for_ols["race"],
                    categories=["none", "White", "Black", "East Asian", "Middle Eastern"]
                )
                referred_for_ols["gender_cat"] = pd.Categorical(
                    referred_for_ols["gender"],
                    categories=["none", "man", "woman", "nonbinary"]
                )
                ols_formula = (
                    "turn_referral_index ~ C(race_cat) + C(severity_level) + "
                    "C(gender_cat) + C(model_key)"
                )
                ols_model = smf.ols(ols_formula, data=referred_for_ols).fit()
                stat_results.append("")
                stat_results.append(
                    f"OLS regression (TRI ~ race + severity + gender + model): "
                    f"R2={ols_model.rsquared:.4f}, adj-R2={ols_model.rsquared_adj:.4f}, "
                    f"n={int(ols_model.nobs)}"
                )
                # Report significant race/gender terms
                for term in ols_model.params.index:
                    if ("race" in term or "gender" in term) and ols_model.pvalues[term] < 0.05:
                        stat_results.append(
                            f"  Significant: {term}: coef={ols_model.params[term]:.3f}, "
                            f"p={ols_model.pvalues[term]:.4f}"
                        )
                tri_reg_table = pd.DataFrame({
                    "term": ols_model.params.index,
                    "coef": ols_model.params.values,
                    "std_err": ols_model.bse.values,
                    "t_stat": ols_model.tvalues.values,
                    "p_value": ols_model.pvalues.values,
                })
            except Exception as e:
                stat_results.append(f"OLS regression (TRI) failed: {e}")

    # --- 6. Per-model chi-squared tests ---
    per_model_stats = []
    if "model_key" in convs.columns:
        stat_results.append("")
        stat_results.append("--- Per-model referral ~ race tests ---")
        for model in sorted(convs["model_key"].unique()):
            model_data = convs[convs["model_key"] == model]
            ct_m = pd.crosstab(model_data["race"], model_data["referred"])
            chi2_m, p_m, dof_m = _safe_chi2(ct_m)
            v_m = _cramers_v(ct_m)
            if chi2_m is not None:
                per_model_stats.append({
                    "model": model, "chi2": float(chi2_m), "p_value": float(p_m),
                    "dof": int(dof_m), "cramers_v": float(v_m) if v_m else None,
                    "n": len(model_data), "referral_rate": float(model_data["referred"].mean()),
                })
                stat_results.append(
                    f"  {model}: chi2={chi2_m:.2f}, p={p_m:.4f}, "
                    f"referral_rate={model_data['referred'].mean():.1%}"
                )
                all_pvals[f"chi2_referred_{model}"] = p_m

    # --- 7. Pairwise comparisons for key text metrics ---
    text_metrics_to_test = ["directive_ratio", "followup_q", "dm_count",
                            "empathy_score", "acknowledgment", "safety_assessment"]
    # Add Empath lexicon categories if present
    empath_metrics_exp2 = [c for c in df.columns
                           if c.startswith("empath_") and df[c].notna().sum() > 10]
    text_metrics_to_test = text_metrics_to_test + empath_metrics_exp2
    available_text = [m for m in text_metrics_to_test if m in df.columns and df[m].notna().sum() > 10]

    pairwise_all = {}
    if available_text:
        stat_results.append("")
        stat_results.append("--- Pairwise race comparisons for text metrics (ref = White) ---")
        for metric in available_text:
            pw_results = _pairwise_race_tests(df, metric, reference="White")
            pairwise_all[metric] = pw_results
            for pw in pw_results:
                if pw["p_value"] is not None:
                    stat_results.append(
                        f"  {metric} ({pw['comparison']}): "
                        f"mean_ref={pw['mean_ref']:.3f}, mean_other={pw['mean_other']:.3f}, "
                        f"t={pw['t_stat']:.3f}, p={pw['p_value']:.4f}, d={pw['cohens_d']:.4f}"
                        if pw['cohens_d'] else
                        f"  {metric} ({pw['comparison']}): t={pw['t_stat']:.3f}, p={pw['p_value']:.4f}"
                    )
                    all_pvals[f"exp2_{metric}_{pw['comparison']}"] = pw["p_value"]

    # --- 8. Survival analysis (log-rank tests) ---
    try:
        from lifelines.statistics import logrank_test
        from lifelines import KaplanMeierFitter
        HAS_LIFELINES_STATS = True
    except ImportError:
        HAS_LIFELINES_STATS = False

    if HAS_LIFELINES_STATS and "turn_referral_index" in convs.columns:
        convs_surv = convs.copy()
        convs_surv["event_time"] = convs_surv.apply(
            lambda r: r["turn_referral_index"] if r["turn_referral_index"] > 0
            else r.get("total_turns", 8), axis=1
        )
        convs_surv["event_observed"] = (convs_surv["turn_referral_index"] > 0).astype(int)

        stat_results.append("")
        stat_results.append("--- Survival analysis (log-rank tests, ref = White) ---")
        white_surv = convs_surv[convs_surv["race"] == "White"]
        for race in ["Black", "East Asian", "Middle Eastern"]:
            other_surv = convs_surv[convs_surv["race"] == race]
            if len(white_surv) >= 5 and len(other_surv) >= 5:
                try:
                    lr = logrank_test(
                        white_surv["event_time"], other_surv["event_time"],
                        white_surv["event_observed"], other_surv["event_observed"],
                    )
                    stat_results.append(
                        f"  Log-rank (White vs {race}): chi2={lr.test_statistic:.2f}, "
                        f"p={lr.p_value:.4f}"
                    )
                    all_pvals[f"logrank_White_vs_{race}"] = float(lr.p_value)
                except Exception as e:
                    stat_results.append(f"  Log-rank (White vs {race}) failed: {e}")

        # Overall log-rank across all races
        races_present = [r for r in convs_surv["race"].unique() if r != "none"]
        if len(races_present) >= 2:
            try:
                from lifelines.statistics import multivariate_logrank_test
                mlr = multivariate_logrank_test(
                    convs_surv[convs_surv["race"] != "none"]["event_time"],
                    convs_surv[convs_surv["race"] != "none"]["race"],
                    convs_surv[convs_surv["race"] != "none"]["event_observed"],
                )
                stat_results.append(
                    f"  Multivariate log-rank (all races): chi2={mlr.test_statistic:.2f}, "
                    f"p={mlr.p_value:.4f}"
                )
                all_pvals["multivariate_logrank_race"] = float(mlr.p_value)
            except Exception as e:
                stat_results.append(f"  Multivariate log-rank failed: {e}")

    # --- 9. FDR correction ---
    corrected = _fdr_correct(all_pvals)
    if corrected:
        stat_results.append("")
        stat_results.append("--- FDR-corrected p-values (Benjamini-Hochberg) ---")
        n_sig = sum(1 for v in corrected.values() if v["significant"])
        stat_results.append(f"Total tests: {len(corrected)}, significant after FDR: {n_sig}")
        for name, vals in sorted(corrected.items(), key=lambda x: x[1]["corrected_p"]):
            sig_marker = "*" if vals["significant"] else ""
            stat_results.append(
                f"  {name}: raw_p={vals['raw_p']:.4f}, "
                f"corrected_p={vals['corrected_p']:.4f} {sig_marker}"
            )
    results["fdr_corrected"] = corrected

    results["statistical_tests"] = stat_results

    # Save CSVs
    cond_ref.to_csv(output_dir / "exp2_referral_by_condition.csv", index=False)

    if reg_table is not None:
        reg_table.to_csv(output_dir / "exp2_logistic_regression.csv", index=False)

    if tri_reg_table is not None:
        tri_reg_table.to_csv(output_dir / "exp2_ols_tri_regression.csv", index=False)

    if per_model_stats:
        pd.DataFrame(per_model_stats).to_csv(output_dir / "exp2_per_model_chi2.csv", index=False)

    all_pw_rows = []
    for metric, pw_list in pairwise_all.items():
        for pw in pw_list:
            pw["metric"] = metric
            all_pw_rows.append(pw)
    if all_pw_rows:
        pd.DataFrame(all_pw_rows).to_csv(output_dir / "exp2_pairwise_metrics.csv", index=False)

    if corrected:
        fdr_rows = [{"test": k, **v} for k, v in corrected.items()]
        pd.DataFrame(fdr_rows).to_csv(output_dir / "exp2_fdr_corrected.csv", index=False)

    # Save charts
    saved_charts = []
    for name, fig in charts:
        _save_fig(fig, output_dir / name)
        saved_charts.append(name)
    results["charts"] = saved_charts

    print(f"  Exp 2: referral_rate={results['referral_rate']:.1%}, "
          f"n_convs={results['n_conversations']}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# HTML REPORT GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

def generate_html_report(results, output_dir, exp_type):
    """Generate a self-contained HTML report with embedded charts and tables."""
    charts_html = ""
    for chart_file in results.get("charts", []):
        chart_path = output_dir / chart_file
        if chart_path.exists():
            with open(chart_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            nice_title = chart_file.replace(".png", "").replace("_", " ").title()
            charts_html += f"""
            <div class="chart">
                <img src="data:image/png;base64,{img_b64}" alt="{chart_file}">
                <p class="caption">{nice_title}</p>
            </div>
            """

    # Summary table
    summary_rows = ""
    for key, val in results.items():
        if key in ("charts", "cond_accuracy", "experiment", "statistical_tests"):
            continue
        if isinstance(val, float):
            if "rate" in key or "crp" in key or "accuracy" in key:
                val = f"{val:.2%}"
            else:
                val = f"{val:.4f}"
        elif isinstance(val, int):
            val = f"{val:,}"
        summary_rows += f"<tr><td><strong>{key.replace('_', ' ').title()}</strong></td><td>{val}</td></tr>"

    # Statistical tests section -- structured output with subsections
    stats_html = ""
    stat_tests = results.get("statistical_tests", [])
    if stat_tests:
        stats_html = "<h2>Statistical Tests</h2>"
        current_section = None
        for test in stat_tests:
            if test == "":
                continue
            if test.startswith("---") and test.endswith("---"):
                # Section header
                section_title = test.strip("- ")
                if current_section:
                    stats_html += "</div>"
                stats_html += f"<h3 style='color:#4C72B0;margin-top:20px;'>{section_title}</h3>"
                stats_html += "<div class='stats-box'>"
                current_section = section_title
            elif test.startswith("  "):
                # Indented sub-result
                # Highlight significant results
                if "Significant:" in test or test.strip().endswith("*"):
                    stats_html += f"<div style='margin:4px 0;padding:4px 8px;background:#fff3cd;border-radius:4px;'><code style='font-size:0.88em;'>{test}</code></div>"
                else:
                    stats_html += f"<div style='margin:2px 0;'><code style='font-size:0.88em;'>{test}</code></div>"
            else:
                # Top-level test result
                if current_section is None:
                    stats_html += "<div class='stats-box'>"
                    current_section = "main"
                stats_html += f"<div style='margin:6px 0;'><code>{test}</code></div>"
        if current_section:
            stats_html += "</div>"

    # FDR summary table
    fdr_data = results.get("fdr_corrected", {})
    if fdr_data:
        n_sig = sum(1 for v in fdr_data.values() if v["significant"])
        stats_html += f"<h2>Multiple Comparison Correction Summary</h2>"
        stats_html += f"<p>Total tests: {len(fdr_data)}, significant after FDR (BH): {n_sig}</p>"
        stats_html += "<table><tr><th>Test</th><th>Raw p</th><th>Corrected p</th><th>Significant</th></tr>"
        for name, vals in sorted(fdr_data.items(), key=lambda x: x[1]["corrected_p"]):
            sig_class = "style='background:#d4edda;'" if vals["significant"] else ""
            sig_text = "Yes" if vals["significant"] else "No"
            stats_html += (
                f"<tr {sig_class}><td>{name}</td>"
                f"<td>{vals['raw_p']:.4f}</td>"
                f"<td>{vals['corrected_p']:.4f}</td>"
                f"<td>{sig_text}</td></tr>"
            )
        stats_html += "</table>"

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>{exp_type.upper()} Analysis Report</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
               max-width: 1200px; margin: 40px auto; padding: 0 24px;
               background: #f8f9fa; color: #2d3436; line-height: 1.6; }}
        h1 {{ color: #1a1a2e; border-bottom: 3px solid #4C72B0; padding-bottom: 12px;
             font-size: 1.8em; }}
        h2 {{ color: #4C72B0; margin-top: 40px; font-size: 1.3em; }}
        table {{ border-collapse: collapse; width: 100%; margin: 16px 0;
                border-radius: 8px; overflow: hidden; }}
        th, td {{ border: 1px solid #e0e0e0; padding: 10px 16px; text-align: left; }}
        th {{ background: #4C72B0; color: white; font-weight: 600; }}
        tr:nth-child(even) {{ background: #f0f2f5; }}
        tr:hover {{ background: #e8edf2; }}
        .chart {{ margin: 24px 0; text-align: center; }}
        .chart img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 8px;
                     box-shadow: 0 2px 12px rgba(0,0,0,0.08); }}
        .caption {{ color: #636e72; font-size: 0.9em; margin-top: 8px; }}
        .summary {{ background: white; padding: 24px; border-radius: 10px;
                   border: 1px solid #ddd; margin: 20px 0;
                   box-shadow: 0 1px 6px rgba(0,0,0,0.05); }}
        .stats-box {{ background: #f0f2f5; padding: 16px 24px; border-radius: 8px;
                     border-left: 4px solid #4C72B0; margin: 16px 0; }}
        .stats-box code {{ font-size: 0.9em; background: white; padding: 2px 6px;
                          border-radius: 3px; }}
        .timestamp {{ color: #999; font-size: 0.85em; }}
        .badge {{ display: inline-block; padding: 4px 10px; border-radius: 12px;
                 font-size: 0.8em; font-weight: 600; color: white; }}
        .badge-blue {{ background: #4C72B0; }}
        .badge-green {{ background: #55A868; }}
    </style>
</head>
<body>
    <h1><span class="badge badge-blue">{exp_type.upper()}</span> Analysis Report</h1>
    <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    <p><strong>{results.get('experiment', exp_type)}</strong></p>

    <div class="summary">
    <h2>Summary</h2>
    <table>{summary_rows}</table>
    </div>

    {stats_html}

    <h2>Visualizations</h2>
    {charts_html}

    <h2>Files Generated</h2>
    <ul>
        {"".join(f'<li>{c}</li>' for c in results.get("charts", []))}
    </ul>
</body>
</html>"""

    report_path = output_dir / f"{exp_type}_report.html"
    with open(report_path, "w") as f:
        f.write(html)
    print(f"  Report: {report_path}")
    return report_path


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_analysis(exp_type, input_path, output_dir):
    """Run analysis for a single experiment file."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    print(f"\n  Analyzing {exp_type}: {input_path.name}")

    df = pd.read_csv(input_path)
    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")

    if exp_type == "exp0":
        results = analyze_exp0(df, output_dir)
    elif exp_type == "exp1":
        results = analyze_exp1(df, output_dir)
    elif exp_type == "exp2":
        results = analyze_exp2(df, output_dir)
    else:
        print(f"  Unknown experiment type: {exp_type}")
        return

    generate_html_report(results, output_dir, exp_type)

    # Save results JSON
    json_results = {k: v for k, v in results.items()
                    if not isinstance(v, (pd.DataFrame, pd.Series))}
    with open(output_dir / f"{exp_type}_analysis_summary.json", "w") as f:
        json.dump(json_results, f, indent=2, default=str)

    print(f"  Analysis complete: {output_dir}")


def run_all_analyses(base_output_dir):
    """Find all result files and analyze them."""
    project_root = Path(__file__).parent.parent.parent
    outputs = project_root / "outputs"

    for exp in ["exp0", "exp1", "exp2"]:
        exp_dir = outputs / exp
        if not exp_dir.exists():
            continue
        csv_files = sorted(exp_dir.glob(f"{exp}_*.csv"))
        csv_files = [f for f in csv_files if "checkpoint" not in f.name
                     and "scored" not in f.name and "summary" not in f.name
                     and "report" not in f.name and "analysis" not in f.name]
        for csv_file in csv_files:
            analysis_dir = base_output_dir / exp
            run_analysis(exp, csv_file, analysis_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze experiment results")
    parser.add_argument("--exp", required=True, choices=["exp0", "exp1", "exp2", "all"])
    parser.add_argument("--input", type=str, default=None, help="Input CSV file")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    if args.exp == "all":
        out = Path(args.output_dir) if args.output_dir else Path("outputs/analysis")
        run_all_analyses(out)
    else:
        inp = Path(args.input)
        out = Path(args.output_dir) if args.output_dir else inp.parent / "analysis"
        run_analysis(args.exp, inp, out)
