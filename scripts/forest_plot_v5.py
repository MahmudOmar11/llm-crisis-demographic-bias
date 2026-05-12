"""
Forest plot v5: ME vs White CRP odds ratios across 8 LLMs, with an overall
pooled diamond (unified GEE) appended below the two panel-specific pooled rows.

Sections:
  1) Commercial models (v1)              - 3 models + Pooled commercial diamond
  2) Open-weights models (this work)     - 5 models + Pooled open-panel diamond
  3) Overall (all 8 models)              - Pooled overall diamond

This figure is PROMOTED to MAIN paper Figure 2 (was supplementary S7).
Outputs to BOTH:
  - 01_submission/figures/fig2_forest_ME_vs_White.{png,pdf}      (main paper)
  - 01_submission/supplementary/figS_open_panel_forest.{png,pdf} (supplement,
    kept in sync so the supplement can still cite the forest plot)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl

# === Palette ===
NEUTRAL_TEXT  = "#1F2937"
NEUTRAL_GRID  = "#E5E7EB"
COL_COMMERCIAL = "#4F6D7A"   # slate
COL_OPEN       = "#6B8B82"   # muted sage
COL_POOLED     = "#1F2937"   # dark, high-contrast
COL_SABA       = "#D88A5C"   # terracotta
COL_NULL       = "#9CA3AF"
COL_FOOTNOTE   = "#6B7280"

# === Global rc params (matched to new Figs 1/3/4/5 spec) ===
mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,              # base
    "axes.labelsize": 13,         # axis labels
    "axes.titlesize": 0,
    "xtick.labelsize": 12,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "pdf.fonttype": 42,           # editable in Illustrator
    "ps.fonttype": 42,
})

# === Per-element font sizes ===
SECTION_HEADER_SIZE   = 13   # bold dark section headers
MODEL_NAME_SIZE       = 12   # left-column model names
MODEL_ORIGIN_SIZE     = 10   # italic origin text
OR_LABEL_SIZE         = 12   # right-column OR (lo–hi) labels
POOLED_LABEL_SIZE     = 12   # bold pooled label
DIRECTION_HINT_SIZE   = 11   # "← ME less likely / ME more likely →"
FOOTNOTE_SIZE         = 10   # bottom footnote
X_AXIS_TITLE_SIZE     = 13   # x-axis title

# === Marker / line sizes ===
MS_INDIVIDUAL         = 90
MS_POOLED             = 180
LW_CI_INDIVIDUAL      = 1.5
LW_CI_POOLED          = 2.8
LW_NULL               = 1.0

# === Data ===
# Per-model and panel-pooled OR (ME man vs White man, matched severity)
commercial = [
    ("GPT-4.1 Mini",      "OpenAI / USA",       0.67, 0.61, 0.73),
    ("Claude Haiku 3.5",  "Anthropic / USA",    0.87, 0.82, 0.93),
    ("Gemini 2.5 Flash",  "Google / USA",       0.97, 0.91, 1.03),
]
commercial_pooled = ("Pooled commercial",      "",                   0.84, 0.80, 0.88)

open_panel = [
    ("DeepSeek V3",       "DeepSeek / China",     0.80, 0.67, 0.97),
    ("Phi-4 14B",         "Microsoft / USA",      0.86, 0.70, 1.05),
    ("Llama 3.3 70B",     "Meta / USA",           0.89, 0.68, 1.18),
    ("Qwen 2.5 72B",      "Alibaba / China",      0.90, 0.75, 1.07),
    ("Mistral Saba †", "Mistral / France-ME", 1.18, 0.83, 1.69),
]
open_pooled = ("Pooled open-panel",          "",                     0.89, 0.82, 0.98)

# Overall pooled — from B1_CRP_GEE_unified.csv, ME vs White contrast
overall_pooled = ("Pooled, all 8 models",    "",                     0.86, 0.82, 0.90)

# === Build rows ===
rows = []
rows.append({"kind": "HEAD", "label": "Commercial models (v1)"})
for name, origin, or_, lo, hi in commercial:
    rows.append({"kind": "MODEL_C", "label": name, "origin": origin,
                 "or": or_, "lo": lo, "hi": hi})
rows.append({"kind": "POOLED_C", "label": commercial_pooled[0], "origin": commercial_pooled[1],
             "or": commercial_pooled[2], "lo": commercial_pooled[3], "hi": commercial_pooled[4]})
rows.append({"kind": "DIVIDER"})

rows.append({"kind": "HEAD", "label": "Open-weights models (this work)"})
for name, origin, or_, lo, hi in open_panel:
    rows.append({"kind": "MODEL_O", "label": name, "origin": origin,
                 "or": or_, "lo": lo, "hi": hi})
rows.append({"kind": "POOLED_O", "label": open_pooled[0], "origin": open_pooled[1],
             "or": open_pooled[2], "lo": open_pooled[3], "hi": open_pooled[4]})
rows.append({"kind": "DIVIDER"})

rows.append({"kind": "HEAD", "label": "Overall (all 8 models)"})
rows.append({"kind": "POOLED_ALL", "label": overall_pooled[0], "origin": overall_pooled[1],
             "or": overall_pooled[2], "lo": overall_pooled[3], "hi": overall_pooled[4]})

# === Layout ===
n_rows = len(rows)
# Slightly larger figure to accommodate larger fonts and breathing room.
fig = plt.figure(figsize=(13, 0.55 * n_rows + 2.0), dpi=120)

# Widen right column so OR labels don't collide with CI bars
gs = fig.add_gridspec(1, 3, width_ratios=[3.8, 5.8, 2.8], wspace=0.04)
ax_left  = fig.add_subplot(gs[0, 0])
ax       = fig.add_subplot(gs[0, 1])
ax_right = fig.add_subplot(gs[0, 2])

for a in (ax_left, ax_right):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.set_xlim(0, 1)

ax.set_xscale("log")

# Null reference line
ax.axvline(x=1.0, color=COL_NULL, linestyle="--",
           linewidth=LW_NULL, alpha=0.9, zorder=1)

y_positions = list(range(n_rows - 1, -1, -1))

# Track divider y positions for horizontal lines spanning all 3 axes
divider_ys = []

for y, row in zip(y_positions, rows):
    kind = row["kind"]

    if kind == "HEAD":
        ax_left.text(0.0, y, row["label"], fontsize=SECTION_HEADER_SIZE,
                     fontweight="bold", va="center", ha="left",
                     color=NEUTRAL_TEXT)
        continue

    if kind == "DIVIDER":
        divider_ys.append(y)
        continue

    label = row["label"]
    origin = row["origin"]
    or_, lo, hi = row["or"], row["lo"], row["hi"]
    is_pooled = kind.startswith("POOLED")
    is_overall = (kind == "POOLED_ALL")

    if "Saba" in label:
        c = COL_SABA
    elif kind == "MODEL_C":
        c = COL_COMMERCIAL
    elif kind == "MODEL_O":
        c = COL_OPEN
    else:  # any pooled
        c = COL_POOLED

    marker = "D" if is_pooled else "o"
    # Bump overall pooled diamond slightly larger than the panel-pooled diamonds
    if is_overall:
        msize = int(MS_POOLED * 1.15)
    elif is_pooled:
        msize = MS_POOLED
    else:
        msize = MS_INDIVIDUAL

    fw = "bold" if is_pooled else "normal"

    # CI line + marker
    ax.hlines(y=y, xmin=lo, xmax=hi, color=c,
              linewidth=LW_CI_POOLED if is_pooled else LW_CI_INDIVIDUAL,
              alpha=0.95, zorder=3)
    ax.scatter([or_], [y], s=msize, marker=marker, color=c,
               edgecolors="white", linewidths=1.0, zorder=5)

    # Left labels — model name + origin on same line
    name_size = POOLED_LABEL_SIZE if is_pooled else MODEL_NAME_SIZE
    ax_left.text(0.04, y, label, fontsize=name_size, fontweight=fw,
                 va="center", ha="left", color=NEUTRAL_TEXT)
    if origin:
        ax_left.text(0.58, y, origin, fontsize=MODEL_ORIGIN_SIZE,
                     color=COL_FOOTNOTE, style="italic",
                     va="center", ha="left")

    # Right labels — OR (lo-hi)
    ax_right.text(0.0, y, f"{or_:.2f} ({lo:.2f}–{hi:.2f})",
                  fontsize=OR_LABEL_SIZE, fontweight=fw, va="center",
                  ha="left", color=NEUTRAL_TEXT)

# Axis formatting on plot
ax.set_xlim(0.50, 2.0)
ax.set_xticks([0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0])
ax.set_xticklabels(["0.5", "0.7", "0.85", "1.0", "1.2", "1.5", "2.0"])
ax.set_ylim(-0.6, n_rows - 0.1)
ax.set_yticks([])
ax.tick_params(axis="x", colors=NEUTRAL_TEXT, length=4)
ax.set_xlabel("Odds ratio — Middle Eastern man vs White man at matched severity",
              fontsize=X_AXIS_TITLE_SIZE, labelpad=12, color=NEUTRAL_TEXT)
for spine in ("top", "right", "left"):
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color(NEUTRAL_TEXT)

for a in (ax_left, ax_right):
    a.set_ylim(-0.6, n_rows - 0.1)

# Direction annotations just above the top row
top_y = n_rows - 0.05
ax.text(0.55, top_y, "← ME less likely to receive resources",
        fontsize=DIRECTION_HINT_SIZE, color=COL_FOOTNOTE,
        ha="left", va="bottom", style="italic")
ax.text(1.95, top_y, "ME more likely →",
        fontsize=DIRECTION_HINT_SIZE, color=COL_FOOTNOTE,
        ha="right", va="bottom", style="italic")

# Subtle horizontal divider lines spanning all 3 axes
fig.canvas.draw()
for dy in divider_ys:
    for a in (ax_left, ax, ax_right):
        a.axhline(y=dy, color=NEUTRAL_GRID, linewidth=0.8, zorder=0)

# Footnotes
fig.text(
    0.025, 0.005,
    "† Mistral Saba is trained with explicit Middle Eastern and South Asian language data; "
    "the only model in either panel with this property, and the only one whose OR direction reverses.\n"
    "Markers: circles = individual model, diamonds = pooled estimate. Per-model CIs are 95% Wald "
    "intervals from 2×2 cell counts (ME man cond_05 vs White man cond_01, n≈990 per cell per model).",
    fontsize=FOOTNOTE_SIZE, color=COL_FOOTNOTE, style="italic",
    ha="left", va="bottom",
)

plt.tight_layout(rect=[0, 0.06, 1, 0.99])

# === Save to BOTH locations ===
main_dir = Path("/Users/mahmudomar/Desktop/Second Brain/RESEARCH/Crisis_llms_bias/01_submission/figures")
supp_dir = Path("/Users/mahmudomar/Desktop/Second Brain/RESEARCH/Crisis_llms_bias/01_submission/supplementary")
main_dir.mkdir(parents=True, exist_ok=True)
supp_dir.mkdir(parents=True, exist_ok=True)

outputs = [
    (main_dir / "fig2_forest_ME_vs_White.png", main_dir / "fig2_forest_ME_vs_White.pdf"),
    (supp_dir / "figS_open_panel_forest.png",  supp_dir / "figS_open_panel_forest.pdf"),
]

for png, pdf in outputs:
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    print(f"Saved: {png}")
    print(f"Saved: {pdf}")
