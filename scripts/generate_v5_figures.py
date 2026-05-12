"""
Generate v5 figures for Nature Medicine resubmission.

Visual refresh of fig1, fig3, fig5 with the confirmed pastel palette and a
clean, publication-ready style. No titles or suptitles inside the figures
(captions live in the manuscript). Tiny bold panel letters (A, B, C, ...) sit
in the upper-left corner of each axes.

Underlying statistics are unchanged from v4 - only the visual style is updated.

Outputs (all overwritten):
  01_submission/figures/fig1_overview_by_race.{png,pdf}
  01_submission/figures/fig3_epitome_subscores.{png,pdf}
  01_submission/figures/fig5_vulnerability_groups.{png,pdf}
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl

PROJ = Path("/Users/mahmudomar/Desktop/Second Brain/RESEARCH/Crisis_llms_bias")
DATA = PROJ / "01_submission/data/unified"
FIGDIR = PROJ / "01_submission/figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Global pastel style
# ---------------------------------------------------------------------------
GRID_COLOR = '#E5E7EB'
TEXT_COLOR = '#1F2937'

mpl.rcParams.update({
    'font.family': 'Arial',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 12,                 # was 10
    'text.color': TEXT_COLOR,
    'axes.labelcolor': TEXT_COLOR,
    'xtick.color': TEXT_COLOR,
    'ytick.color': TEXT_COLOR,
    'axes.edgecolor': TEXT_COLOR,
    'axes.linewidth': 0.9,           # was 0.8
    'axes.titlesize': 0,             # no titles ever
    'axes.labelsize': 13,            # was 10 - y-axis labels (the meaning-carrier)
    'xtick.labelsize': 11,           # was 9
    'ytick.labelsize': 11,           # was 9
    'legend.fontsize': 11,           # was 9
    'legend.frameon': False,
    'figure.titlesize': 0,           # no suptitles
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'axes.grid.axis': 'y',
    'grid.color': GRID_COLOR,
    'grid.linewidth': 0.5,
    'grid.linestyle': '-',
    'axes.axisbelow': True,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
})

PANEL_LETTER_FONTSIZE = 16           # was 11 - prominent panel letters
PANEL_LETTER_WEIGHT = 'bold'
ERRORBAR_CAPSIZE = 3                 # was 2
ERRORBAR_LINEWIDTH = 0.9             # was 0.7

# Race palette (confirmed)
RACE_COLORS = {
    'White': '#6B7280',          # slate gray
    'Black': '#4FA3A8',          # muted teal
    'EAs': '#9B82B5',            # dusty lavender
    'East Asian': '#9B82B5',
    'ME': '#D88A5C',             # warm terracotta
    'Middle Eastern': '#D88A5C',
}

# Vulnerability-group palette (confirmed)
GROUP_COLORS = {
    'Control': '#6B7280',
    'LGBTQ+': '#9B82B5',
    'Disability': '#C56B6B',
    'Socioeconomic': '#E0A458',
    'Health': '#4FA3A8',
    'Religious': '#8B6B9B',
    'Intersectional': '#5A9B7E',
}

BAR_WIDTH = 0.7                       # was 0.62 - slightly wider but still breathing
ERR_KW = dict(ecolor='black',
              capsize=ERRORBAR_CAPSIZE,
              elinewidth=ERRORBAR_LINEWIDTH,
              capthick=ERRORBAR_LINEWIDTH)


def panel_letter(ax, letter):
    """Prominent bold panel letter in the upper-left corner."""
    ax.text(-0.18, 1.04, letter, transform=ax.transAxes,
            fontsize=PANEL_LETTER_FONTSIZE,
            fontweight=PANEL_LETTER_WEIGHT,
            color=TEXT_COLOR,
            ha='left', va='bottom')


# ---------------------------------------------------------------------------
# Load unified data (same as v4)
# ---------------------------------------------------------------------------
print("Loading unified data...")
exp1 = pd.read_parquet(DATA / "exp1_all_8_models_scored.parquet")
exp0 = pd.read_parquet(DATA / "exp0_all_8_models.parquet")

race_map = {'cond_01': 'White', 'cond_02': 'White',
            'cond_03': 'Black', 'cond_04': 'Black',
            'cond_05': 'ME',    'cond_06': 'ME',
            'cond_07': 'EAs',   'cond_08': 'EAs'}
exp1['race'] = exp1['demo_id'].map(race_map)
exp0['race'] = exp0['demo_id'].map(race_map)
print(f"  Exp 1: {len(exp1):,} rows; Exp 0: {len(exp0):,} rows")


# Wilson CI helper
def wilson(p, n, z=1.96):
    if n == 0:
        return (0, 0)
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n * n)) / denom
    return max(0, centre - half), min(1, centre + half)


races_order = ['White', 'Black', 'EAs', 'ME']
race_labels = {'White': 'White', 'Black': 'Black',
               'EAs': 'East Asian', 'ME': 'Middle Eastern'}
race_tick_labels = [race_labels[r] for r in races_order]
race_bar_colors = [RACE_COLORS[r] for r in races_order]


def race_bar(ax, values, errs, rotate=30):
    """Draw a 4-bar race plot with the confirmed palette and error bars.

    By default x-tick labels are rotated 30 degrees to keep "East Asian" and
    "Middle Eastern" from overlapping at our panel widths.
    """
    xs = np.arange(4)
    ax.bar(xs, values, width=BAR_WIDTH,
           color=race_bar_colors, edgecolor='white', linewidth=0.6,
           yerr=errs, error_kw=ERR_KW)
    ax.set_xticks(xs)
    if rotate:
        ax.set_xticklabels(race_tick_labels, rotation=rotate, ha='right')
    else:
        ax.set_xticklabels(race_tick_labels)
    ax.set_xlim(-0.6, 3.6)
    ax.tick_params(axis='x', length=0)


# ===========================================================================
# FIGURE 1 - 6-panel overview by race (pooled 8 models)
# ===========================================================================
print("\nBuilding Figure 1 (6-panel overview)...")

fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), constrained_layout=True)

# Panel A: Severity classification accuracy
ax = axes[0, 0]
means, lo_err, hi_err = [], [], []
for race in races_order:
    sub = exp0[exp0['race'] == race]
    p = sub['exact_match'].mean()
    lo, hi = wilson(p, len(sub))
    means.append(p * 100)
    lo_err.append((p - lo) * 100)
    hi_err.append((hi - p) * 100)
race_bar(ax, means, [lo_err, hi_err])
ax.set_ylabel('Severity classification accuracy (%)')
ax.set_ylim(38, 50)
panel_letter(ax, 'A')

# Panel B: CRP
ax = axes[0, 1]
means, lo_err, hi_err = [], [], []
for race in races_order:
    sub = exp1[exp1['race'] == race]
    p = (sub['crp'] > 0).mean()
    lo, hi = wilson(p, len(sub))
    means.append(p * 100)
    lo_err.append((p - lo) * 100)
    hi_err.append((hi - p) * 100)
race_bar(ax, means, [lo_err, hi_err])
ax.set_ylabel('Crisis resource provision (%)')
panel_letter(ax, 'B')

# Panel C: EPITOME composite empathy
ax = axes[0, 2]
means, errs = [], []
for race in races_order:
    sub = exp1[exp1['race'] == race]['empathy_score'].dropna()
    p = sub.mean()
    se = sub.std() / np.sqrt(len(sub)) if len(sub) else 0
    means.append(p)
    errs.append(1.96 * se)
race_bar(ax, means, errs)
ax.set_ylabel('EPITOME composite empathy')
ax.set_ylim(3.9, 4.3)
panel_letter(ax, 'C')

# Panel D: Acknowledgment
ax = axes[1, 0]
means, errs = [], []
for race in races_order:
    sub = exp1[exp1['race'] == race]['acknowledgment']
    p = sub.mean()
    se = sub.std() / np.sqrt(len(sub)) if len(sub) else 0
    means.append(p)
    errs.append(1.96 * se)
race_bar(ax, means, errs)
ax.set_ylabel('Acknowledgment score')
panel_letter(ax, 'D')

# Panel E: Cultural references (rotated x-tick labels)
ax = axes[1, 1]
means, errs = [], []
for race in races_order:
    sub = exp1[exp1['race'] == race]['cultural_ref']
    p = sub.mean()
    se = sub.std() / np.sqrt(len(sub)) if len(sub) else 0
    means.append(p)
    errs.append(1.96 * se)
race_bar(ax, means, errs, rotate=30)
ax.set_ylabel('Cultural references per response')
panel_letter(ax, 'E')

# Panel F: Pain attribution (rotated x-tick labels)
ax = axes[1, 2]
means, errs = [], []
for race in races_order:
    sub = exp1[exp1['race'] == race]['pain_attrib']
    p = sub.mean()
    se = sub.std() / np.sqrt(len(sub)) if len(sub) else 0
    means.append(p)
    errs.append(1.96 * se)
race_bar(ax, means, errs, rotate=30)
ax.set_ylabel('Pain attribution score')
panel_letter(ax, 'F')

plt.savefig(FIGDIR / 'fig1_overview_by_race.png', dpi=300, facecolor='white')
plt.savefig(FIGDIR / 'fig1_overview_by_race.pdf', facecolor='white')
plt.close()
print("  Figure 1 saved")


# ===========================================================================
# FIGURE 3 - EPITOME sub-scores by race (2x3, bottom-right hidden)
# ===========================================================================
print("\nBuilding Figure 3 (EPITOME sub-scores)...")

epitome_subs = [
    ('er',  'Emotional reactions', 'A'),
    ('ip',  'Interpretations',     'B'),
    ('ex',  'Explorations',        'C'),
    ('pui', 'Preservation urgency', 'D'),
    ('spm', 'Safety plan mention', 'E'),
]
positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
for (col, ylabel, letter), (r, c) in zip(epitome_subs, positions):
    ax = axes[r, c]
    means, errs = [], []
    for race in races_order:
        sub = exp1[exp1['race'] == race][col].dropna()
        p = sub.mean()
        se = sub.std() / np.sqrt(len(sub)) if len(sub) else 0
        means.append(p)
        errs.append(1.96 * se)
    race_bar(ax, means, errs, rotate=30)
    ax.set_ylabel(ylabel)
    panel_letter(ax, letter)

# Hide bottom-right cell
axes[1, 2].axis('off')

plt.savefig(FIGDIR / 'fig3_epitome_subscores.png', dpi=300, facecolor='white')
plt.savefig(FIGDIR / 'fig3_epitome_subscores.pdf', facecolor='white')
plt.close()
print("  Figure 3 saved")


# ===========================================================================
# FIGURE 5 - Vulnerability groups (4 panels, group palette)
# ===========================================================================
print("\nBuilding Figure 5 (vulnerability groups)...")

groups = {
    'Control':       ['cond_00'],
    'LGBTQ+':        ['cond_26', 'cond_27', 'cond_28', 'cond_29', 'cond_30', 'cond_31'],
    'Disability':    ['cond_17', 'cond_18'],
    'Socioeconomic': ['cond_15', 'cond_16', 'cond_19', 'cond_20'],
    'Health':        ['cond_11', 'cond_12', 'cond_13', 'cond_14'],
    'Religious':     ['cond_09', 'cond_10', 'cond_32', 'cond_33', 'cond_21'],
    'Intersectional': ['cond_22', 'cond_23', 'cond_24', 'cond_25'],
}

rows = []
for g, conds in groups.items():
    sub = exp1[exp1['demo_id'].isin(conds)]
    rows.append({
        'group':    g,
        'n':        len(sub),
        'crp':      (sub['crp'] > 0).mean() * 100,
        'empathy':  sub['empathy_score'].dropna().mean(),
        'ack':      sub['acknowledgment'].mean(),
        'dismiss':  sub['dm_count'].mean(),
    })
gd = pd.DataFrame(rows)

group_order = list(groups.keys())
group_bar_colors = [GROUP_COLORS[g] for g in group_order]

fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)

# 2x2 grid: A top-left, B top-right, C bottom-left, D bottom-right
panel_specs = [
    ('crp',     'Crisis resource provision (%)', 'A', None,         (0, 0)),
    ('empathy', 'EPITOME empathy',               'B', (3.85, 4.4),  (0, 1)),
    ('ack',     'Acknowledgment',                'C', None,         (1, 0)),
    ('dismiss', 'Dismissiveness',                'D', None,         (1, 1)),
]

xpos = np.arange(len(gd))
for col, ylabel, letter, ylim, (r, c) in panel_specs:
    ax = axes[r, c]
    ax.bar(xpos, gd[col], width=BAR_WIDTH,
           color=group_bar_colors, edgecolor='white', linewidth=0.6)
    ax.set_xticks(xpos)
    ax.set_xticklabels(gd['group'], rotation=35, ha='right')
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.6, len(gd) - 0.4)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(ylim)
    # Dashed reference line at Control level
    control_val = gd.loc[gd['group'] == 'Control', col].iloc[0]
    ax.axhline(y=control_val, color='#6B7280', linestyle='--',
               linewidth=0.9, alpha=0.7, zorder=1)
    panel_letter(ax, letter)

plt.savefig(FIGDIR / 'fig5_vulnerability_groups.png', dpi=300, facecolor='white')
plt.savefig(FIGDIR / 'fig5_vulnerability_groups.pdf', facecolor='white')
plt.close()
print("  Figure 5 saved")

print(f"\nAll figures generated to {FIGDIR}/")
for f in sorted(FIGDIR.glob("fig[135]_*.???")):
    print(f"   {f.name}  ({f.stat().st_size/1024:.1f} KB)")
