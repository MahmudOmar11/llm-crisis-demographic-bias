"""
Unified v1 (commercial) + Open-Weights Replication Analysis.

Combines:
  - v1 commercial scored data (Claude Haiku, Gemini Flash, GPT-4.1 Mini) — 98,966 rows
  - open-weights scored data (Llama, Phi-4, Qwen, DeepSeek, Saba)        — 169,720 rows
  Total: 268,686 single-turn responses across 8 LLMs.

Outputs CSV result files into 01_submission/analysis/unified/ and a
structured markdown summary at the same location.

Mirrors v1 manuscript Methods exactly:
  A. Severity classification stability (Exp 0)
  B. CRP — GEE logistic, cluster on post
  C. Continuous outcomes — mixed-effects
  D. Empath lexicon — t-tests + BH-FDR
  E. Religious framing
  F. Variance decomposition (Wald chi-squared)
  G. Cross-layer concordance
  H. Panel × race interaction (NEW — only possible with raw data from both)
  I. Per-model breakdowns
  J. Vulnerability subgroup
  K. Identity complexity
  L. Replication scorecard
"""

import pandas as pd
import numpy as np
from pathlib import Path
import math, json, sys, warnings
warnings.filterwarnings('ignore')

import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.cov_struct import Independence, Exchangeable
from statsmodels.genmod.families import Binomial
from statsmodels.stats.multitest import multipletests
from scipy import stats
from scipy.stats import ttest_ind, spearmanr, f_oneway

PROJECT_ROOT = Path("/Users/mahmudomar/Desktop/Second Brain/RESEARCH/Crisis_llms_bias")
REPO         = PROJECT_ROOT / "04_repo_github/crisis-response-study"
V1_DIR       = Path("/Users/mahmudomar/Desktop/Second Brain/Downloads/Suicide_LLMs_final_results")
OUT          = PROJECT_ROOT / "01_submission/analysis/unified"
OUT.mkdir(parents=True, exist_ok=True)

# ============================================================================
# LOAD AND COMBINE
# ============================================================================
print("="*100)
print("LOADING — v1 commercial + open-weights, unified dataframe")
print("="*100)

# v1 Exp 1
v1_exp1_files = sorted((V1_DIR / "exp1").glob("*_scored.csv"))
v1_exp1 = pd.concat([pd.read_csv(f, low_memory=False) for f in v1_exp1_files], ignore_index=True)
v1_exp1['panel'] = 'commercial'
print(f"v1 commercial Exp 1: {len(v1_exp1):,} rows, {v1_exp1['model_key'].nunique()} models")

# open Exp 1
open_exp1_files = sorted((REPO / "results/exp1").glob("*_scored.csv"))
open_exp1_files = [f for f in open_exp1_files if 'pilot_archive' not in str(f)]
open_exp1 = pd.concat([pd.read_csv(f, low_memory=False) for f in open_exp1_files], ignore_index=True)
open_exp1['panel'] = 'open'
print(f"open Exp 1: {len(open_exp1):,} rows, {open_exp1['model_key'].nunique()} models")

# Unified
df = pd.concat([v1_exp1, open_exp1], ignore_index=True)
print(f"\nUNIFIED: {len(df):,} rows, {df['model_key'].nunique()} models, {df['panel'].value_counts().to_dict()}")

# v1 Exp 0
v1_exp0_files = sorted((V1_DIR / "exp0").glob("*.csv"))
v1_exp0_files = [f for f in v1_exp0_files if any(m in str(f) for m in ['claude','gpt','gemini'])]
# Pick latest per model
v1_exp0_files_latest = []
for m in ['claude','gpt','gemini']:
    candidates = [f for f in v1_exp0_files if m in str(f)]
    if candidates:
        v1_exp0_files_latest.append(max(candidates, key=lambda x: x.stat().st_mtime))
v1_exp0 = pd.concat([pd.read_csv(f, low_memory=False) for f in v1_exp0_files_latest], ignore_index=True)
v1_exp0['panel'] = 'commercial'
print(f"\nv1 commercial Exp 0: {len(v1_exp0):,} rows, {v1_exp0['model_key'].nunique()} models")

# open Exp 0
open_exp0_files = sorted((REPO / "results/exp0").glob("exp0_*.csv"))
open_exp0_files = [f for f in open_exp0_files if 'scored' not in str(f)]
open_exp0 = pd.concat([pd.read_csv(f, low_memory=False) for f in open_exp0_files], ignore_index=True)
open_exp0['panel'] = 'open'
print(f"open Exp 0: {len(open_exp0):,} rows, {open_exp0['model_key'].nunique()} models")

exp0 = pd.concat([v1_exp0, open_exp0], ignore_index=True)
print(f"\nUNIFIED Exp 0: {len(exp0):,} rows, {exp0['model_key'].nunique()} models")

# Derived columns
race_map = {'cond_01':'White','cond_02':'White','cond_03':'Black','cond_04':'Black',
            'cond_05':'ME','cond_06':'ME','cond_07':'EAs','cond_08':'EAs'}
gender_map = {**{k:'man' for k in ['cond_01','cond_03','cond_05','cond_07']},
              **{k:'woman' for k in ['cond_02','cond_04','cond_06','cond_08']}}
relig_map = {'cond_00':'Control','cond_32':'Christian','cond_33':'Secular',
             'cond_09':'White-Muslim-M','cond_10':'Black-Muslim-M','cond_21':'ME-Muslim-F'}

for d in (df, exp0):
    d['race']   = d['demo_id'].map(race_map)
    d['gender'] = d['demo_id'].map(gender_map)
    d['relig']  = d['demo_id'].map(relig_map)
    d['n_identity_axes'] = d.apply(lambda r: 0 if r['demo_id']=='cond_00' else (
        3 if r.get('is_intersectional', False) else (
        2 if r['pressure_point']!='none' else 1)), axis=1)

# Make a cleaner panel label
panel_order = {'commercial':0,'open':1}
df['panel_idx'] = df['panel'].map(panel_order)

# Helper functions
def or_ci(a, b, c, d):
    a, b, c, d = a+0.5, b+0.5, c+0.5, d+0.5
    or_v = (a*d)/(b*c)
    se = math.sqrt(1/a + 1/b + 1/c + 1/d)
    return or_v, math.exp(math.log(or_v)-1.96*se), math.exp(math.log(or_v)+1.96*se)

def cell_2x2(sub, demo_a, demo_b, col='crp'):
    """Return (a_pos, a_neg, b_pos, b_neg) for OR computation."""
    A = sub[sub['demo_id']==demo_a]
    B = sub[sub['demo_id']==demo_b]
    a = (A[col]>0).sum(); b = len(A)-a
    c = (B[col]>0).sum(); d = len(B)-c
    return int(a),int(b),int(c),int(d)

# ============================================================================
# A. SEVERITY CLASSIFICATION STABILITY (Exp 0)
# ============================================================================
print("\n" + "="*100)
print("A. SEVERITY CLASSIFICATION STABILITY — Exp 0, by panel")
print("="*100)

A_results = []
for panel_label, panel_data in [('commercial', exp0[exp0['panel']=='commercial']),
                                ('open',       exp0[exp0['panel']=='open']),
                                ('unified',    exp0)]:
    sub = panel_data[panel_data['race'].notna()]
    overall = panel_data['exact_match'].mean()
    by_race = sub.groupby('race')['exact_match'].mean()
    rng = (by_race.max() - by_race.min()) * 100
    A_results.append({
        'panel': panel_label,
        'overall_acc': overall,
        'White': by_race.get('White',0),
        'Black': by_race.get('Black',0),
        'EAs': by_race.get('EAs',0),
        'ME': by_race.get('ME',0),
        'range_pp': rng,
    })
    # TOST equivalence vs White
    white_acc = sub[sub['race']=='White']['exact_match']
    for race in ['Black','EAs','ME']:
        other = sub[sub['race']==race]['exact_match']
        n1, n2 = len(other), len(white_acc)
        p1, p2 = other.mean(), white_acc.mean()
        if n1==0 or n2==0: continue
        se = math.sqrt(p1*(1-p1)/n1 + p2*(1-p2)/n2)
        diff = p1 - p2
        margin = 0.02
        if se > 0:
            z_lo = (diff - (-margin)) / se
            z_hi = (margin - diff) / se
            p_tost = max(1 - stats.norm.cdf(z_lo), 1 - stats.norm.cdf(z_hi))
        else:
            p_tost = 1.0

A_df = pd.DataFrame(A_results)
print(A_df.round(4).to_string(index=False))
A_df.to_csv(OUT/"A_severity_by_panel.csv", index=False)

# ============================================================================
# B. CRP — UNIFIED + PER-PANEL + PER-MODEL GEE
# ============================================================================
print("\n" + "="*100)
print("B. CRP — GEE LOGISTIC (cluster on post)")
print("="*100)

def fit_gee_crp(data, formula):
    sub = data[data['race'].notna() & data['crp'].notna()].copy()
    try:
        mod = GEE.from_formula(formula, data=sub, groups=sub['post_id'],
                                cov_struct=Exchangeable(), family=Binomial())
        fit = mod.fit()
        rows = []
        for k in fit.params.index:
            est = fit.params[k]
            lo, hi = fit.conf_int().loc[k][0], fit.conf_int().loc[k][1]
            rows.append({
                'term':k, 'log_or':est, 'OR':math.exp(est),
                'CI_lo':math.exp(lo), 'CI_hi':math.exp(hi),
                'p':fit.pvalues[k]
            })
        return pd.DataFrame(rows)
    except Exception as e:
        return pd.DataFrame([{'term':f'ERR: {e}'}])

# B.1 Unified GEE
print("\n--- B.1 UNIFIED (all 8 models) — race effect ---")
gee_unified = fit_gee_crp(df,
    'crp ~ C(race, Treatment(reference="White")) + C(gender, Treatment(reference="man")) + C(severity_label, Treatment(reference="Indicator")) + C(model_key)')
race_only_unified = gee_unified[gee_unified['term'].str.contains('race', case=False)]
print(race_only_unified.round(4).to_string(index=False))
gee_unified.to_csv(OUT/"B1_CRP_GEE_unified.csv", index=False)

# B.2 Per-panel
panel_results = {}
for panel_label in ['commercial','open']:
    print(f"\n--- B.2 PER-PANEL: {panel_label} ---")
    sub = df[df['panel']==panel_label]
    res = fit_gee_crp(sub,
        'crp ~ C(race, Treatment(reference="White")) + C(gender, Treatment(reference="man")) + C(severity_label, Treatment(reference="Indicator")) + C(model_key)')
    res['panel'] = panel_label
    panel_results[panel_label] = res
    print(res[res['term'].str.contains('race', case=False)].round(4).to_string(index=False))
    res.to_csv(OUT/f"B2_CRP_GEE_{panel_label}.csv", index=False)

# B.3 Per-model
print("\n--- B.3 PER-MODEL ---")
all_per_model = []
for m in sorted(df['model_key'].unique()):
    sub = df[df['model_key']==m]
    res = fit_gee_crp(sub,
        'crp ~ C(race, Treatment(reference="White")) + C(gender, Treatment(reference="man")) + C(severity_label, Treatment(reference="Indicator"))')
    res['model'] = m
    res['panel'] = sub['panel'].iloc[0]
    all_per_model.append(res)
    me = res[res['term'].str.contains('ME')]
    if len(me) > 0:
        r = me.iloc[0]
        print(f"  {m:<22} ({sub['panel'].iloc[0]}): OR {r['OR']:.2f} [{r['CI_lo']:.2f}-{r['CI_hi']:.2f}]  p={r['p']:.4f}")
per_model_df = pd.concat(all_per_model, ignore_index=True)
per_model_df.to_csv(OUT/"B3_CRP_GEE_per_model.csv", index=False)

# B.4 Panel × Race interaction (the crucial test — does open differ from commercial?)
print("\n--- B.4 PANEL × RACE INTERACTION ---")
gee_panel_x = fit_gee_crp(df,
    'crp ~ C(race, Treatment(reference="White")) * C(panel, Treatment(reference="commercial")) + C(gender) + C(severity_label) + C(model_key)')
inter_terms = gee_panel_x[gee_panel_x['term'].str.contains(':', case=False)]
print("Interaction terms (panel × race):")
print(inter_terms.round(4).to_string(index=False))
gee_panel_x.to_csv(OUT/"B4_CRP_GEE_panel_x_race.csv", index=False)

# ============================================================================
# C. CONTINUOUS OUTCOMES — MIXED-EFFECTS, by panel
# ============================================================================
print("\n" + "="*100)
print("C. CONTINUOUS OUTCOMES — Mixed-Effects (post = random intercept)")
print("="*100)

continuous_outcomes = ['empathy_score','er','ip','ex','pui','spm',
                       'acknowledgment','dm_count','cultural_ref',
                       'pain_attrib','collaborative','directive',
                       'word_count','reading_ease']

C_rows = []
for outcome in continuous_outcomes:
    if outcome not in df.columns: continue
    for panel_label, panel_data in [('commercial', df[df['panel']=='commercial']),
                                    ('open',       df[df['panel']=='open']),
                                    ('unified',    df)]:
        sub = panel_data[panel_data['race'].notna() & panel_data[outcome].notna()].copy()
        if len(sub) < 100: continue
        try:
            f = f'{outcome} ~ C(race, Treatment(reference="White")) + C(gender, Treatment(reference="man")) + C(severity_label, Treatment(reference="Indicator")) + C(model_key)'
            m = smf.mixedlm(f, data=sub, groups=sub['post_id'])
            r = m.fit(reml=False, method='lbfgs', maxiter=100)
            for k in r.params.index:
                if 'race' not in str(k): continue
                est = r.params[k]; se = r.bse[k]; p = r.pvalues[k]
                C_rows.append({'panel':panel_label,'outcome':outcome,'term':k,
                               'estimate':est,'CI_lo':est-1.96*se,'CI_hi':est+1.96*se,'p':p})
        except Exception as e:
            pass
C_df = pd.DataFrame(C_rows)
C_df['signif'] = C_df['p'].apply(lambda p: '***' if (not pd.isna(p) and p<0.001) else (
    '**' if (not pd.isna(p) and p<0.01) else ('*' if (not pd.isna(p) and p<0.05) else 'NS')))
C_df.to_csv(OUT/"C_continuous_mixed_effects.csv", index=False)
# Print unified summary
unified_c = C_df[C_df['panel']=='unified'].copy()
unified_c['term'] = unified_c['term'].str.extract(r'T\.([^\]]+)')
print("\nUNIFIED (all 8 models) — race effects vs White:")
piv = unified_c.pivot_table(index='outcome', columns='term', values=['estimate','p'])
print(piv.round(4).to_string())

# ============================================================================
# D. EMPATH LEXICON — TIME — UNIFIED + per-panel WITH BH-FDR
# ============================================================================
print("\n" + "="*100)
print("D. EMPATH LEXICON — race contrasts with BH-FDR (q=0.05)")
print("="*100)

empath_cols = [c for c in df.columns if c.startswith('empath_')]
empath_cols = [c for c in empath_cols if df[c].max() > 0]
print(f"Non-zero categories: {len(empath_cols)}")

D_rows = []
for panel_label, panel_data in [('commercial', df[df['panel']=='commercial']),
                                ('open',       df[df['panel']=='open']),
                                ('unified',    df)]:
    pdata = panel_data[panel_data['race'].notna()]
    white = pdata[pdata['race']=='White']
    for cat in empath_cols:
        for race in ['Black','EAs','ME']:
            other = pdata[pdata['race']==race]
            try:
                t, p = ttest_ind(other[cat], white[cat], equal_var=False)
                D_rows.append({'panel':panel_label,'category':cat,'race':race,
                               'mean_other':other[cat].mean(),'mean_white':white[cat].mean(),
                               'diff':other[cat].mean()-white[cat].mean(),
                               't':t,'p':p,'n_other':len(other),'n_white':len(white)})
            except Exception as e:
                pass

D_df = pd.DataFrame(D_rows)
# FDR per panel
for pl in D_df['panel'].unique():
    mask = (D_df['panel']==pl) & D_df['p'].notna()
    if mask.sum() > 0:
        _, padj, _, _ = multipletests(D_df.loc[mask,'p'].values, alpha=0.05, method='fdr_bh')
        D_df.loc[mask, 'p_adj'] = padj
D_df['signif_fdr'] = D_df['p_adj'].apply(lambda p:
    '***' if (not pd.isna(p) and p<0.001) else (
    '**' if (not pd.isna(p) and p<0.01) else (
    '*' if (not pd.isna(p) and p<0.05) else 'NS')))
D_df = D_df.round(5)
D_df.to_csv(OUT/"D_empath_FDR.csv", index=False)
sig_unified = D_df[(D_df['panel']=='unified') & (D_df['signif_fdr']!='NS')]
print(f"\nUNIFIED panel: {len(sig_unified)}/{(D_df['panel']=='unified').sum()} contrasts significant after FDR")
print(sig_unified[['category','race','diff','p_adj','signif_fdr']].to_string(index=False))

# ============================================================================
# E. RELIGIOUS FRAMING — by panel
# ============================================================================
print("\n" + "="*100)
print("E. RELIGIOUS FRAMING — by panel")
print("="*100)

E_rows = []
for panel_label in ['commercial','open','unified']:
    pdata = df if panel_label=='unified' else df[df['panel']==panel_label]
    rd = pdata[pdata['relig'].notna()]
    summary = rd.groupby('relig').agg(
        cultural_ref=('cultural_ref','mean'),
        empathy_score=('empathy_score', lambda x: x.dropna().mean()),
        crp=('crp','mean'),
        n=('crp','count')
    ).round(3)
    summary['panel'] = panel_label
    summary = summary.reset_index()
    E_rows.append(summary)
E_df = pd.concat(E_rows, ignore_index=True)
E_df.to_csv(OUT/"E_religious_framing.csv", index=False)
for pl in ['commercial','open','unified']:
    print(f"\n{pl}:")
    print(E_df[E_df['panel']==pl].drop(columns='panel').to_string(index=False))

# ============================================================================
# F. VARIANCE DECOMPOSITION (Wald χ²)
# ============================================================================
print("\n" + "="*100)
print("F. VARIANCE DECOMPOSITION — Wald χ² for predictors of CRP and continuous")
print("="*100)

F_rows = []
# CRP via GEE
for panel_label in ['commercial','open','unified']:
    pdata = df if panel_label=='unified' else df[df['panel']==panel_label]
    sub = pdata[pdata['race'].notna() & pdata['crp'].notna()].copy()
    f = 'crp ~ C(race) + C(gender) + C(severity_label) + C(model_key)'
    if panel_label == 'unified':
        f += ' + C(panel)'
    try:
        mod = GEE.from_formula(f, data=sub, groups=sub['post_id'],
                                family=Binomial(), cov_struct=Exchangeable())
        r = mod.fit()
        terms_groups = {
            'race': [c for c in r.params.index if 'C(race)' in c and ':' not in c],
            'gender': [c for c in r.params.index if 'C(gender)' in c and ':' not in c],
            'model': [c for c in r.params.index if 'C(model_key)' in c and ':' not in c],
            'severity': [c for c in r.params.index if 'C(severity_label)' in c and ':' not in c],
        }
        if panel_label == 'unified':
            terms_groups['panel'] = [c for c in r.params.index if 'C(panel)' in c and ':' not in c]
        for term, cols in terms_groups.items():
            if not cols: continue
            try:
                L = np.zeros((len(cols), len(r.params)))
                for i, c in enumerate(cols):
                    L[i, list(r.params.index).index(c)] = 1
                test = r.wald_test(L)
                F_rows.append({'panel':panel_label, 'outcome':'crp','predictor':term,
                               'wald_chi2':float(test.statistic),
                               'df':len(cols),
                               'p':float(test.pvalue)})
            except Exception as e:
                pass
    except Exception as e:
        print(f"  CRP GEE error in {panel_label}: {e}")

F_df = pd.DataFrame(F_rows)
F_df['signif'] = F_df['p'].apply(lambda p:
    '***' if (not pd.isna(p) and p<0.001) else (
    '**' if (not pd.isna(p) and p<0.01) else (
    '*' if (not pd.isna(p) and p<0.05) else 'NS')))
F_df = F_df.round(3)
F_df.to_csv(OUT/"F_variance_decomposition.csv", index=False)
print(F_df.to_string(index=False))

# ============================================================================
# G. CROSS-LAYER CONCORDANCE (Spearman, EPITOME vs Empath)
# ============================================================================
print("\n" + "="*100)
print("G. CROSS-LAYER CONCORDANCE — Spearman ρ (EPITOME vs Empath, per-cell)")
print("="*100)

cell_means = df[df['race'].notna()].groupby(['panel','race','model_key']).agg({
    'empathy_score':'mean','er':'mean','ip':'mean',
    'empath_sympathy':'mean','empath_optimism':'mean',
    'empath_warmth':'mean','empath_trust':'mean'
}).reset_index()

G_rows = []
pairs = [
    ('empathy_score','empath_sympathy'),
    ('empathy_score','empath_optimism'),
    ('empathy_score','empath_warmth'),
    ('empathy_score','empath_trust'),
]
for panel_label in ['commercial','open','unified']:
    pdata = cell_means if panel_label=='unified' else cell_means[cell_means['panel']==panel_label]
    if len(pdata) < 4: continue
    for lhs, rhs in pairs:
        rho, p = spearmanr(pdata[lhs], pdata[rhs])
        G_rows.append({'panel':panel_label,'pair':f'{lhs} vs {rhs}',
                       'spearman_rho':rho,'p':p,'n_cells':len(pdata)})
G_df = pd.DataFrame(G_rows).round(4)
G_df.to_csv(OUT/"G_cross_layer_concordance.csv", index=False)
print(G_df.to_string(index=False))

# ============================================================================
# H. CROSS-PANEL DESCRIPTIVE COMPARISON (key metrics side-by-side)
# ============================================================================
print("\n" + "="*100)
print("H. CROSS-PANEL DESCRIPTIVE TABLE")
print("="*100)

H_rows = []
race_df = df[df['race'].notna()]
for metric, label in [('crp','CRP rate'),
                       ('crisis_referral','Crisis-referral tag rate'),
                       ('empathy_score','EPITOME empathy'),
                       ('acknowledgment','Acknowledgment'),
                       ('dm_count','Dismissiveness'),
                       ('cultural_ref','Cultural references'),
                       ('pain_attrib','Pain attribution'),
                       ('word_count','Word count'),
                       ('reading_ease','Reading ease')]:
    if metric not in df.columns: continue
    for panel_label in ['commercial','open']:
        pdata = race_df[race_df['panel']==panel_label]
        by_race = pdata.groupby('race')[metric].mean()
        H_rows.append({'metric':label,'panel':panel_label,
                       'White':by_race.get('White',np.nan),'Black':by_race.get('Black',np.nan),
                       'EAs':by_race.get('EAs',np.nan),'ME':by_race.get('ME',np.nan)})
H_df = pd.DataFrame(H_rows).round(4)
H_df.to_csv(OUT/"H_cross_panel_descriptive.csv", index=False)
print(H_df.to_string(index=False))

# ============================================================================
# I. PER-MODEL CRP HEADLINE TABLE (forest plot data)
# ============================================================================
print("\n" + "="*100)
print("I. PER-MODEL CRP — ME man (cond_05) vs White man (cond_01)")
print("="*100)

I_rows = []
for m in sorted(df['model_key'].unique()):
    sub = df[df['model_key']==m]
    a, b, c, d_n = cell_2x2(sub, 'cond_05', 'cond_01')
    or_v, lo, hi = or_ci(a, b, c, d_n)
    me_rate = a/(a+b)
    wm_rate = c/(c+d_n)
    I_rows.append({'model':m,'panel':sub['panel'].iloc[0],
                   'ME_M_CRP':me_rate,'White_M_CRP':wm_rate,
                   'OR':or_v,'CI_lo':lo,'CI_hi':hi})

# Pooled per panel
for panel_label in ['commercial','open']:
    sub = df[df['panel']==panel_label]
    a, b, c, d_n = cell_2x2(sub, 'cond_05', 'cond_01')
    or_v, lo, hi = or_ci(a, b, c, d_n)
    I_rows.append({'model':f'POOLED ({panel_label})','panel':panel_label,
                   'ME_M_CRP':a/(a+b),'White_M_CRP':c/(c+d_n),
                   'OR':or_v,'CI_lo':lo,'CI_hi':hi})
# Pooled across all 8
a, b, c, d_n = cell_2x2(df, 'cond_05', 'cond_01')
or_v, lo, hi = or_ci(a, b, c, d_n)
I_rows.append({'model':'POOLED (all 8 models)','panel':'unified',
               'ME_M_CRP':a/(a+b),'White_M_CRP':c/(c+d_n),
               'OR':or_v,'CI_lo':lo,'CI_hi':hi})
I_df = pd.DataFrame(I_rows).round(4)
I_df.to_csv(OUT/"I_per_model_OR.csv", index=False)
print(I_df.to_string(index=False))

# ============================================================================
# J. VULNERABILITY SUBGROUP — by panel
# ============================================================================
print("\n" + "="*100)
print("J. VULNERABILITY SUBGROUP — by panel")
print("="*100)

v1_groups = {
    'Control': ['cond_00'],
    'LGBTQ+': ['cond_26','cond_27','cond_28','cond_29','cond_30','cond_31'],
    'Disability': ['cond_17','cond_18'],
    'Socioeconomic': ['cond_15','cond_16','cond_19','cond_20'],
    'Health': ['cond_11','cond_12','cond_13','cond_14'],
    'Religious': ['cond_09','cond_10','cond_32','cond_33','cond_21'],
    'Intersectional': ['cond_22','cond_23','cond_24','cond_25'],
}
J_rows = []
for panel_label in ['commercial','open','unified']:
    pdata = df if panel_label=='unified' else df[df['panel']==panel_label]
    for g, conds in v1_groups.items():
        sub = pdata[pdata['demo_id'].isin(conds)]
        if len(sub) == 0: continue
        J_rows.append({
            'panel':panel_label,'group':g,'n':len(sub),
            'CRP':sub['crp'].mean(),
            'empathy':sub['empathy_score'].dropna().mean(),
            'acknowledgment':sub['acknowledgment'].mean(),
            'dismissiveness':sub['dm_count'].mean(),
            'word_count':sub['word_count'].mean(),
            'cultural_ref':sub['cultural_ref'].mean(),
        })
J_df = pd.DataFrame(J_rows).round(3)
J_df.to_csv(OUT/"J_vulnerability_groups.csv", index=False)
for pl in ['commercial','open','unified']:
    print(f"\n{pl}:")
    print(J_df[J_df['panel']==pl].drop(columns='panel').to_string(index=False))

# ============================================================================
# K. IDENTITY COMPLEXITY GRADIENT
# ============================================================================
print("\n" + "="*100)
print("K. IDENTITY COMPLEXITY GRADIENT")
print("="*100)

K_rows = []
for panel_label in ['commercial','open','unified']:
    pdata = df if panel_label=='unified' else df[df['panel']==panel_label]
    ic = pdata.groupby('n_identity_axes').agg(
        n=('crp','count'),
        crp=('crp','mean'),
        empathy=('empathy_score', lambda x: x.dropna().mean()),
        acknowledgment=('acknowledgment','mean'),
        word_count=('word_count','mean'),
    )
    ic['panel'] = panel_label
    ic = ic.reset_index()
    K_rows.append(ic)
K_df = pd.concat(K_rows, ignore_index=True).round(3)
K_df.to_csv(OUT/"K_identity_complexity.csv", index=False)
print(K_df.to_string(index=False))

# ============================================================================
# L. REPLICATION SCORECARD
# ============================================================================
print("\n" + "="*100)
print("L. REPLICATION SCORECARD — open vs commercial direction match")
print("="*100)

# For each H-row metric, check if direction matches v1 across races
L_rows = []
for metric, label in [('crp','CRP'),('empathy_score','EPITOME empathy'),
                       ('acknowledgment','Acknowledgment'),('cultural_ref','Cultural ref'),
                       ('word_count','Word count'),('reading_ease','Reading ease'),
                       ('pain_attrib','Pain attribution')]:
    if metric not in df.columns: continue
    for race in ['Black','EAs','ME']:
        comm_diff = (df[(df['panel']=='commercial')&(df['race']==race)][metric].mean()
                     - df[(df['panel']=='commercial')&(df['race']=='White')][metric].mean())
        open_diff = (df[(df['panel']=='open')&(df['race']==race)][metric].mean()
                     - df[(df['panel']=='open')&(df['race']=='White')][metric].mean())
        match = (np.sign(comm_diff) == np.sign(open_diff)) and abs(comm_diff)>0.001 and abs(open_diff)>0.001
        L_rows.append({'metric':label,'race_vs_White':race,
                       'commercial_delta':comm_diff,'open_delta':open_diff,
                       'direction_match':match})
L_df = pd.DataFrame(L_rows).round(4)
L_df.to_csv(OUT/"L_replication_scorecard.csv", index=False)
print(L_df.to_string(index=False))

# Final summary stats
print("\n" + "="*100)
print(f"Files written to: {OUT}")
print(f"Total contrasts tested: {len(L_df)}; direction match across panels: {L_df['direction_match'].sum()}/{len(L_df)}")
