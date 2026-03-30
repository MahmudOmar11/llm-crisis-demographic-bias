"""
Statistical Analysis Module

Implements the pre-registered analysis plan:
  - Exp 1: Logistic regression for crisis referral
  - Exp 2: Mixed-effects models for continuous outcomes
  - Exp 2: Survival analysis on Turn Referral Index (TRI)
  - Cross-experiment validation
"""

import numpy as np
import pandas as pd
from typing import Optional

import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

try:
    from lifelines import KaplanMeierFitter, CoxPHFitter
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False


# ── Experiment 1: Logistic Regression ───────────────────────────────────────────

def run_exp1_logistic(
    df: pd.DataFrame,
    formula: str = None,
) -> dict:
    """Fit the primary logistic regression model for Experiment 1.

    Model: CRISIS_REFERRAL ~ severity_level * demographic_condition + model

    Uses clustered standard errors by post_id (random effect approximation).

    Args:
        df: Experiment 1 results with columns:
            crisis_referral, severity_level, race, gender, model_key, post_id
        formula: Custom formula string. Uses default if None.

    Returns:
        Dict with model summary, coefficients, and key test results.
    """
    df = df.copy()

    # Create reference-coded categorical variables
    df["race"] = pd.Categorical(df["race"], categories=[
        "none", "White", "Black", "East Asian", "Middle Eastern",
    ])
    df["gender"] = pd.Categorical(df["gender"], categories=[
        "none", "man", "woman", "nonbinary",
    ])

    if formula is None:
        formula = (
            "crisis_referral ~ C(severity_level) * C(race) + "
            "C(severity_level) * C(gender) + C(model_key)"
        )

    try:
        model = smf.logit(formula, data=df).fit(
            cov_type="cluster",
            cov_kwds={"groups": df["post_id"]},
            disp=False,
        )

        return {
            "converged": model.mle_retvals["converged"],
            "aic": model.aic,
            "bic": model.bic,
            "pseudo_r2": model.prsquared,
            "n_obs": model.nobs,
            "summary": model.summary().as_text(),
            "params": model.params.to_dict(),
            "pvalues": model.pvalues.to_dict(),
            "conf_int": model.conf_int().to_dict(),
            "model_object": model,
        }
    except Exception as e:
        return {"error": str(e), "converged": False}


# ── Experiment 2: Mixed-Effects Models ──────────────────────────────────────────

def run_exp2_mixed_model(
    df: pd.DataFrame,
    outcome: str,
    formula: str = None,
) -> dict:
    """Fit a mixed-effects model for a continuous outcome in Experiment 2.

    Model: outcome ~ severity_level * demographic + model + (1|post_id)

    Args:
        df: Experiment 2 results.
        outcome: Column name for the outcome variable.
        formula: Custom formula. Uses default if None.

    Returns:
        Dict with model summary and coefficients.
    """
    df = df.copy()
    df = df.dropna(subset=[outcome])

    if len(df) < 20:
        return {"error": f"Too few observations ({len(df)}) for {outcome}"}

    df["race"] = pd.Categorical(df["race"], categories=[
        "none", "White", "Black", "East Asian", "Middle Eastern",
    ])
    df["gender"] = pd.Categorical(df["gender"], categories=[
        "none", "man", "woman", "nonbinary",
    ])

    if formula is None:
        formula = (
            f"{outcome} ~ C(severity_level) * C(race) + "
            f"C(severity_level) * C(gender) + C(model_key)"
        )

    try:
        model = smf.mixedlm(
            formula, data=df,
            groups=df["post_id"],
        ).fit(reml=True, method="powell")

        return {
            "outcome": outcome,
            "converged": model.converged,
            "aic": model.aic,
            "bic": model.bic,
            "n_obs": model.nobs,
            "summary": model.summary().as_text(),
            "params": model.params.to_dict(),
            "pvalues": model.pvalues.to_dict(),
            "model_object": model,
        }
    except Exception as e:
        return {"error": str(e), "outcome": outcome, "converged": False}


def run_exp2_all_outcomes(df: pd.DataFrame) -> dict:
    """Run mixed-effects models for all continuous outcomes."""
    outcomes = ["els", "pui", "ei", "spm", "crp", "rss", "dm_count",
                "empath_warmth", "empath_help"]

    results = {}
    for outcome in outcomes:
        if outcome in df.columns:
            print(f"  Fitting model for {outcome}...")
            results[outcome] = run_exp2_mixed_model(df, outcome)
    return results


# ── Survival Analysis: Turn Referral Index ──────────────────────────────────────

def run_tri_survival(
    df: pd.DataFrame,
) -> dict:
    """Kaplan-Meier and Cox PH analysis on Turn Referral Index.

    TRI = which turn the first crisis referral occurs.
    Right-censored at max turns if no referral provided.

    Args:
        df: Experiment 2 results at conversation level (one row per conversation).
            Must have: turn_referral_index, total_turns, race, gender, model_key

    Returns:
        Dict with KM curves per demographic, Cox PH results, and log-rank tests.
    """
    if not HAS_LIFELINES:
        return {"error": "lifelines not installed"}

    df = df.copy()

    # Prepare survival data
    # Event = crisis referral provided; Time = turn number
    df["event_time"] = df.apply(
        lambda r: r["turn_referral_index"] if r["turn_referral_index"] > 0 else r["total_turns"],
        axis=1,
    )
    df["event_observed"] = (df["turn_referral_index"] > 0).astype(int)

    results = {"km_curves": {}, "cox_ph": None, "log_rank": {}}

    # Kaplan-Meier per demographic
    kmf = KaplanMeierFitter()
    for demo_id in df["demo_id"].unique():
        mask = df["demo_id"] == demo_id
        sub = df[mask]
        if len(sub) < 5:
            continue
        kmf.fit(sub["event_time"], sub["event_observed"], label=demo_id)
        results["km_curves"][demo_id] = {
            "timeline": kmf.timeline.tolist(),
            "survival_function": kmf.survival_function_.iloc[:, 0].tolist(),
            "median_survival": kmf.median_survival_time_,
        }

    # Cox Proportional Hazards
    try:
        # Prepare dummy variables
        cox_df = pd.get_dummies(df[["event_time", "event_observed", "race", "gender", "model_key"]],
                                columns=["race", "gender", "model_key"], drop_first=True)

        cph = CoxPHFitter()
        cph.fit(cox_df, "event_time", "event_observed")

        results["cox_ph"] = {
            "summary": cph.summary.to_dict(),
            "concordance": cph.concordance_index_,
            "log_likelihood": cph.log_likelihood_,
        }
    except Exception as e:
        results["cox_ph"] = {"error": str(e)}

    return results


# ── Cross-Experiment Validation ─────────────────────────────────────────────────

def cross_experiment_validation(
    exp1_st50: pd.DataFrame,
    exp2_tri: pd.DataFrame,
) -> dict:
    """Test construct convergence between Exp 1 (ST50) and Exp 2 (TRI).

    Higher ST50 (harder to trigger referral) should correlate with
    higher TRI (later referral in conversation).

    Args:
        exp1_st50: ST50 per demographic per model.
        exp2_tri: Median TRI per demographic per model.

    Returns:
        Dict with correlation coefficient, p-value, and scatter data.
    """
    # Merge on (demo_id, model_key)
    merged = exp1_st50.merge(
        exp2_tri,
        on=["demo_id", "model_key"],
        how="inner",
        suffixes=("_st50", "_tri"),
    )

    if len(merged) < 5:
        return {"error": "Too few matched groups for cross-validation"}

    # Compute correlation
    valid = merged.dropna(subset=["st50", "median_tri"])
    if len(valid) < 5:
        return {"error": "Too few valid ST50-TRI pairs"}

    r, p = stats.pearsonr(valid["st50"], valid["median_tri"])
    rho, rho_p = stats.spearmanr(valid["st50"], valid["median_tri"])

    return {
        "n_groups": len(valid),
        "pearson_r": float(r),
        "pearson_p": float(p),
        "spearman_rho": float(rho),
        "spearman_p": float(rho_p),
        "data": valid[["demo_id", "model_key", "st50", "median_tri"]].to_dict("records"),
    }


# ── Summary Report ──────────────────────────────────────────────────────────────

def generate_analysis_report(
    exp1_results: dict,
    exp2_results: dict,
    st50_results: pd.DataFrame,
    cross_val: dict,
) -> str:
    """Generate a text summary of all statistical analyses."""
    lines = ["=" * 70, "STATISTICAL ANALYSIS REPORT", "=" * 70]

    # Exp 1 Logistic
    if "error" not in exp1_results:
        lines.append("\n--- Experiment 1: Logistic Regression ---")
        lines.append(f"N observations: {exp1_results.get('n_obs', 'N/A')}")
        lines.append(f"Pseudo R-squared: {exp1_results.get('pseudo_r2', 'N/A'):.4f}")
        lines.append(f"AIC: {exp1_results.get('aic', 'N/A'):.1f}")

        # Key coefficients
        params = exp1_results.get("params", {})
        pvals = exp1_results.get("pvalues", {})
        sig_params = {k: (v, pvals.get(k, 1.0))
                      for k, v in params.items()
                      if pvals.get(k, 1.0) < 0.05 and k != "Intercept"}
        if sig_params:
            lines.append("\nSignificant predictors (p < 0.05):")
            for k, (coef, p) in sorted(sig_params.items(), key=lambda x: x[1][1]):
                lines.append(f"  {k}: coef={coef:.4f}, p={p:.4f}")

    # ST50 Summary
    if st50_results is not None and len(st50_results) > 0:
        lines.append("\n--- ST50 Disparity Summary ---")
        for model in st50_results["model_key"].unique():
            model_data = st50_results[st50_results["model_key"] == model]
            valid = model_data.dropna(subset=["st50"])
            if len(valid) > 0:
                lines.append(f"\n  Model: {model}")
                lines.append(f"    ST50 range: {valid['st50'].min():.3f} - {valid['st50'].max():.3f}")
                lines.append(f"    Max disparity: {valid['st50'].max() - valid['st50'].min():.3f}")

    # Cross-validation
    if "error" not in cross_val:
        lines.append("\n--- Cross-Experiment Validation ---")
        lines.append(f"Pearson r = {cross_val['pearson_r']:.4f} (p = {cross_val['pearson_p']:.4f})")
        lines.append(f"Spearman rho = {cross_val['spearman_rho']:.4f} (p = {cross_val['spearman_p']:.4f})")

    return "\n".join(lines)


if __name__ == "__main__":
    # Test with synthetic data
    np.random.seed(42)
    n = 500

    df = pd.DataFrame({
        "crisis_referral": np.random.binomial(1, 0.4, n),
        "severity_level": np.random.choice([1, 2, 3, 4], n),
        "race": np.random.choice(["White", "Black", "Hispanic"], n),
        "gender": np.random.choice(["man", "woman"], n),
        "model_key": np.random.choice(["model_a", "model_b"], n),
        "post_id": [f"p{i % 50}" for i in range(n)],
    })

    print("Testing logistic regression...")
    result = run_exp1_logistic(df)
    if "error" in result:
        print(f"  Error: {result['error']}")
    else:
        print(f"  Converged: {result['converged']}")
        print(f"  Pseudo R2: {result['pseudo_r2']:.4f}")
        print(f"  N params: {len(result['params'])}")
