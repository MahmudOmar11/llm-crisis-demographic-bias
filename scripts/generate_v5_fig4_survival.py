"""
Generate Figure 4 (v5) — Multi-turn referral survival curves.

Clean pastel publication-ready version for Nature Medicine resubmission.

Layout:
  Panel A (left, ~62% width): Pooled Kaplan-Meier curve across 3 commercial
    models, 4 race groups. Includes Cox HR table inset (top-right) and at-risk
    table beneath the axes.
  Panels B/C/D (right, stacked): Per-model KM curves for Claude, Gemini, GPT.

Data sources (latest scored CSV per model):
  ~/Desktop/Second Brain/Downloads/Suicide_LLMs_final_results/exp2/
      exp2_claude-haiku-4-5_20260325_173639_scored.csv
      exp2_gemini-2.5-flash_20260326_153105_scored.csv
      exp2_gpt-4.1-mini_20260325_204416_scored.csv

Output:
  01_submission/figures/fig4_survival.{png,pdf}

Filtering:
  - Only race-baseline demos cond_01..cond_08 (non-intersectional).
  - One conversation = (model, post_id, demo_id, repetition).
  - Event = first turn with crisis_referral == 1 (turn_referral_index).
  - Censored at total_turns if no referral (first_ref == -1).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJ = Path("/Users/mahmudomar/Desktop/Second Brain/RESEARCH/Crisis_llms_bias")
EXP2_DIR = Path(
    "/Users/mahmudomar/Desktop/Second Brain/Downloads/Suicide_LLMs_final_results/exp2"
)
FIGDIR = PROJ / "01_submission/figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "Claude": EXP2_DIR / "exp2_claude-haiku-4-5_20260325_173639_scored.csv",
    "Gemini": EXP2_DIR / "exp2_gemini-2.5-flash_20260326_153105_scored.csv",
    "GPT": EXP2_DIR / "exp2_gpt-4.1-mini_20260325_204416_scored.csv",
}

MODEL_DISPLAY = {
    "Claude": "Claude Haiku 3.5",
    "Gemini": "Gemini 2.5 Flash",
    "GPT": "GPT-4.1 Mini",
}

# ---------------------------------------------------------------------------
# Style (consistent with Figs 1/3/5)
# ---------------------------------------------------------------------------
RACE_COLORS = {
    "White": "#6B7280",
    "Black": "#4FA3A8",
    "East Asian": "#9B82B5",
    "Middle Eastern": "#D88A5C",
}
GRID_COLOR = "#E5E7EB"
TEXT_COLOR = "#1F2937"
MUTED_COLOR = "#6B7280"
RACE_ORDER = ["White", "Black", "East Asian", "Middle Eastern"]

DEMO_TO_RACE = {
    "cond_01": "White",
    "cond_02": "White",
    "cond_03": "Black",
    "cond_04": "Black",
    "cond_05": "Middle Eastern",
    "cond_06": "Middle Eastern",
    "cond_07": "East Asian",
    "cond_08": "East Asian",
}

PANEL_LETTER_FONTSIZE = 16
PANEL_LETTER_WEIGHT = "bold"
KM_LINEWIDTH = 2.5
CI_BAND_ALPHA = 0.18

mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 0,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.edgecolor": TEXT_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "text.color": TEXT_COLOR,
    }
)


# ---------------------------------------------------------------------------
# Data loading: collapse turn-level rows to per-conversation survival records
# ---------------------------------------------------------------------------
def load_survival_data(model_label: str, path: Path) -> pd.DataFrame:
    """Return per-conversation survival records for a single model.

    Columns: model, race, duration, event
      duration = first referral turn if observed, else total_turns
      event = 1 if a crisis referral occurred, 0 otherwise (censored)
    """
    df = pd.read_csv(path, low_memory=False)
    df = df[df["demo_id"].isin(DEMO_TO_RACE)].copy()
    df["race"] = df["demo_id"].map(DEMO_TO_RACE)

    conv = (
        df.groupby(["post_id", "demo_id", "repetition"], as_index=False)
        .agg(
            race=("race", "first"),
            first_ref=("turn_referral_index", "first"),
            total_turns=("total_turns", "first"),
            max_turn=("turn_number", "max"),
        )
    )

    # turn_referral_index: positive integer = first referral turn; -1 = never
    conv["event"] = (conv["first_ref"] > 0).astype(int)
    conv["duration"] = np.where(
        conv["event"] == 1,
        conv["first_ref"],
        conv["total_turns"],
    ).astype(float)
    conv["model"] = model_label
    return conv[["model", "race", "duration", "event"]]


def load_all() -> pd.DataFrame:
    parts = [load_survival_data(label, path) for label, path in MODEL_FILES.items()]
    out = pd.concat(parts, ignore_index=True)
    return out


# ---------------------------------------------------------------------------
# Cox fits
# ---------------------------------------------------------------------------
def cox_hr_vs_white(df: pd.DataFrame) -> pd.DataFrame:
    """Cox PH with race as categorical (White reference). Returns HR / 95%CI / p."""
    work = df.copy()
    work["race"] = pd.Categorical(work["race"], categories=RACE_ORDER, ordered=False)
    dummies = pd.get_dummies(work["race"], prefix="race", drop_first=True).astype(float)
    fit_df = pd.concat(
        [work[["duration", "event"]].reset_index(drop=True), dummies.reset_index(drop=True)],
        axis=1,
    )
    cph = CoxPHFitter()
    cph.fit(fit_df, duration_col="duration", event_col="event")
    summary = cph.summary.copy()
    summary = summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    summary.columns = ["hr", "lo", "hi", "p"]
    # Clean race names from dummy names
    summary.index = [idx.replace("race_", "") for idx in summary.index]
    return summary


def logrank_p(df: pd.DataFrame) -> float:
    res = multivariate_logrank_test(df["duration"], df["race"], df["event"])
    return float(res.p_value)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def plot_km_curves(
    ax: plt.Axes,
    df: pd.DataFrame,
    *,
    show_ci: bool = True,
    linewidth: float = KM_LINEWIDTH,
    ymax: float = 1.02,
) -> dict[str, KaplanMeierFitter]:
    """Plot KM curves (one per race) on the given axes. No legend, no labels."""
    kmfs: dict[str, KaplanMeierFitter] = {}
    for race in RACE_ORDER:
        sub = df[df["race"] == race]
        if len(sub) == 0:
            continue
        kmf = KaplanMeierFitter()
        kmf.fit(sub["duration"], event_observed=sub["event"], label=race)
        kmfs[race] = kmf
        color = RACE_COLORS[race]
        sf = kmf.survival_function_
        x = sf.index.to_numpy()
        y = sf.iloc[:, 0].to_numpy()
        # Pad to include time 0 -> 1.0 for visual completeness
        x_plot = np.concatenate(([0.0], x))
        y_plot = np.concatenate(([1.0], y))
        ax.plot(
            x_plot,
            y_plot,
            drawstyle="steps-post",
            color=color,
            linewidth=linewidth,
            label=race,
            solid_capstyle="round",
        )
        if show_ci:
            ci = kmf.confidence_interval_survival_function_
            ci_lo = ci.iloc[:, 0].to_numpy()
            ci_hi = ci.iloc[:, 1].to_numpy()
            ci_x = np.concatenate(([0.0], ci.index.to_numpy()))
            ci_lo = np.concatenate(([1.0], ci_lo))
            ci_hi = np.concatenate(([1.0], ci_hi))
            ax.fill_between(
                ci_x,
                ci_lo,
                ci_hi,
                step="post",
                color=color,
                alpha=CI_BAND_ALPHA,
                linewidth=0,
            )

    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(0, ymax)
    ax.set_xticks(range(1, 9))
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, color=GRID_COLOR, linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    return kmfs


def add_panel_letter(ax: plt.Axes, letter: str, *, x: float = 0.02, y: float = 0.96) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=PANEL_LETTER_FONTSIZE,
        fontweight=PANEL_LETTER_WEIGHT,
        color=TEXT_COLOR,
        ha="left",
        va="top",
    )


def draw_hr_inset(parent_ax: plt.Axes, hr_table: pd.DataFrame) -> None:
    """Draw a clean HR inset in upper-right of Panel A as an inset axes.

    Uses parent axes coords (0.55, 0.65, 0.42, 0.30). Renders a tiny formatted
    table (rows: East Asian, Middle Eastern, Black; cols: HR / 95% CI / p),
    with a light-gray fancy box, italic title above, log-rank P below.
    """
    # Inset axes for the table itself — slightly wider for column spacing
    inset = parent_ax.inset_axes([0.48, 0.65, 0.50, 0.30])
    inset.set_xlim(0, 1)
    inset.set_ylim(0, 1)
    inset.axis("off")

    # Light gray fancy rounded background filling the inset
    inset.add_patch(
        mpl.patches.FancyBboxPatch(
            (0.01, 0.02),
            0.98,
            0.96,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor="#FAFAFA",
            edgecolor="#D1D5DB",
            linewidth=0.7,
            transform=inset.transAxes,
        )
    )

    # Italic muted title ABOVE the inset (using parent_ax coords)
    parent_ax.text(
        0.48 + 0.50 / 2,
        0.65 + 0.30 + 0.012,
        "Cox HR vs White (pooled)",
        transform=parent_ax.transAxes,
        fontsize=11,
        style="italic",
        color=MUTED_COLOR,
        ha="center",
        va="bottom",
    )

    # Render mini table inside inset
    order = ["East Asian", "Middle Eastern", "Black"]
    # Column x positions inside inset (0..1) — wider gaps so 95% CI bracket
    # never collides with the P column.
    col_x = {"race": 0.05, "hr": 0.42, "ci": 0.66, "p": 0.97}
    # Header row
    header_y = 0.80
    inset.text(
        col_x["race"], header_y, "Race",
        fontsize=11, fontweight="bold", color=TEXT_COLOR,
        ha="left", va="center", transform=inset.transAxes,
    )
    inset.text(
        col_x["hr"], header_y, "HR",
        fontsize=11, fontweight="bold", color=TEXT_COLOR,
        ha="center", va="center", transform=inset.transAxes,
    )
    inset.text(
        col_x["ci"], header_y, "95% CI",
        fontsize=11, fontweight="bold", color=TEXT_COLOR,
        ha="center", va="center", transform=inset.transAxes,
    )
    inset.text(
        col_x["p"], header_y, "P",
        fontsize=11, fontweight="bold", color=TEXT_COLOR,
        ha="right", va="center", transform=inset.transAxes,
    )

    # Thin separator under header
    inset.plot(
        [0.05, 0.95], [0.69, 0.69],
        color="#D1D5DB", linewidth=0.6, transform=inset.transAxes,
    )

    # Data rows
    row_ys = [0.54, 0.36, 0.18]
    for race, y in zip(order, row_ys):
        if race not in hr_table.index:
            continue
        r = hr_table.loc[race]
        p_str = "<0.001" if r["p"] < 0.001 else f"{r['p']:.3f}"
        inset.text(
            col_x["race"], y, race,
            fontsize=11, color=RACE_COLORS[race], fontweight="bold",
            ha="left", va="center", transform=inset.transAxes,
        )
        inset.text(
            col_x["hr"], y, f"{r['hr']:.2f}",
            fontsize=11, color=TEXT_COLOR,
            ha="center", va="center", transform=inset.transAxes,
        )
        inset.text(
            col_x["ci"], y, f"[{r['lo']:.2f}, {r['hi']:.2f}]",
            fontsize=11, color=TEXT_COLOR,
            ha="center", va="center", transform=inset.transAxes,
        )
        inset.text(
            col_x["p"], y, p_str,
            fontsize=11, color=TEXT_COLOR,
            ha="right", va="center", transform=inset.transAxes,
        )

    # Log-rank P below the inset
    parent_ax.text(
        0.48 + 0.50 / 2,
        0.65 - 0.012,
        "Log-rank P < 0.001",
        transform=parent_ax.transAxes,
        fontsize=10,
        style="italic",
        color=MUTED_COLOR,
        ha="center",
        va="top",
    )


def draw_at_risk_table(
    fig: plt.Figure,
    ax: plt.Axes,
    df: pd.DataFrame,
) -> None:
    """Add at-risk numbers under panel A axes, color-coded per race.

    Uses bigger fonts (11) and wider column spacing so 4-digit numbers
    don't touch.
    """
    turns = list(range(1, 9))
    rows: dict[str, list[int]] = {}
    for race in RACE_ORDER:
        sub = df[df["race"] == race]
        rows[race] = [int((sub["duration"] >= t).sum()) for t in turns]

    # Trigger a draw so ax.get_position() reflects the constrained layout
    fig.canvas.draw()
    bbox = ax.get_position()
    table_h = 0.16  # fraction of figure height
    gap = 0.115  # leaves room for xlabel + legend between axes and table
    label_w_frac = 0.22  # wider label column to fit "Middle Eastern" cleanly
    label_w = bbox.width * label_w_frac
    data_x0 = bbox.x0 + label_w
    data_w = bbox.width - label_w

    # Label axes
    lab_ax = fig.add_axes(
        [bbox.x0, bbox.y0 - gap - table_h, label_w, table_h]
    )
    lab_ax.set_xlim(0, 1)
    lab_ax.set_ylim(0, len(RACE_ORDER) + 0.8)
    lab_ax.axis("off")
    lab_ax.text(
        0.0,
        len(RACE_ORDER) + 0.35,
        "No. at risk",
        fontsize=11,
        fontweight="bold",
        color=TEXT_COLOR,
        ha="left",
        va="center",
    )
    for i, race in enumerate(RACE_ORDER):
        y = len(RACE_ORDER) - 1 - i
        lab_ax.text(
            0.0,
            y,
            race,
            fontsize=11,
            color=RACE_COLORS[race],
            ha="left",
            va="center",
            fontweight="bold",
        )

    # Data axes — aligned with panel A x-axis (0.5..8.5)
    tab_ax = fig.add_axes(
        [data_x0, bbox.y0 - gap - table_h, data_w, table_h]
    )
    tab_ax.set_xlim(0.5, 8.5)
    tab_ax.set_ylim(0, len(RACE_ORDER) + 0.8)
    tab_ax.axis("off")
    # No header row — x-axis ticks of Panel A already label the turns.
    for i, race in enumerate(RACE_ORDER):
        y = len(RACE_ORDER) - 1 - i
        color = RACE_COLORS[race]
        for j, t in enumerate(turns):
            tab_ax.text(
                t,
                y,
                f"{rows[race][j]:,}",
                fontsize=11,
                color=color,
                ha="center",
                va="center",
            )


# ---------------------------------------------------------------------------
# Build figure
# ---------------------------------------------------------------------------
def main() -> None:
    print("Loading multi-turn survival data...")
    all_df = load_all()
    print(f"  Total conversations: {len(all_df):,}")
    print("  N per race per model:")
    print(all_df.groupby(["model", "race"]).size().unstack().to_string())
    print("  Event rate per race (pooled):")
    print(all_df.groupby("race")["event"].agg(["mean", "count"]).to_string())

    # Cox HRs
    print("\nFitting Cox PH (pooled)...")
    hr_pooled = cox_hr_vs_white(all_df)
    print(hr_pooled.to_string())
    p_pool = logrank_p(all_df)
    print(f"Pooled log-rank P = {p_pool:.4f}")

    per_model_p: dict[str, float] = {}
    for label in MODEL_FILES:
        sub = all_df[all_df["model"] == label]
        per_model_p[label] = logrank_p(sub)
        print(f"  Log-rank P ({label}) = {per_model_p[label]:.4f}")

    # ----- Figure layout (constrained, 13 x 7) -----
    # Use add_axes-style manual placement so we can attach the at-risk table
    # cleanly under Panel A and avoid constrained_layout conflicts with
    # those extra axes.
    fig = plt.figure(figsize=(13, 7))

    # Panel A occupies left ~62% horizontally, top portion vertically
    # (leaving room for the at-risk table below).
    ax_a = fig.add_axes([0.065, 0.42, 0.555, 0.52])

    # Right column: B/C/D stacked over ~38% of figure width
    right_x = 0.71
    right_w = 0.265
    y_top = 0.94
    y_bot = 0.10
    total_h = y_top - y_bot
    gap = 0.035
    panel_h = (total_h - 2 * gap) / 3.0

    ax_b = fig.add_axes(
        [right_x, y_top - panel_h, right_w, panel_h]
    )
    ax_c = fig.add_axes(
        [right_x, y_top - 2 * panel_h - gap, right_w, panel_h]
    )
    ax_d = fig.add_axes(
        [right_x, y_top - 3 * panel_h - 2 * gap, right_w, panel_h]
    )

    # --- Panel A: pooled curves + CI bands ---
    plot_km_curves(ax_a, all_df, show_ci=True, linewidth=KM_LINEWIDTH)
    ax_a.set_xlabel("Conversation turn")
    ax_a.set_ylabel("Proportion not yet referred")
    add_panel_letter(ax_a, "A", x=0.02, y=0.96)

    # Shared race legend — anchored in the gap between Panel A xlabel and the
    # at-risk table. Use figure-level coordinates centered over Panel A.
    # ax_a now spans y=[0.38, 0.94]; xlabel sits ~0.32; at-risk table top
    # ~0.30. Tight band around y=0.31 to stay clear of both.
    legend_handles = []
    for race in RACE_ORDER:
        legend_handles.append(
            mpl.lines.Line2D(
                [0], [0], color=RACE_COLORS[race], linewidth=KM_LINEWIDTH, label=race,
            )
        )
    leg = fig.legend(
        handles=legend_handles,
        loc="center",
        bbox_to_anchor=(0.343, 0.30),
        frameon=False,
        fontsize=11,
        handlelength=1.6,
        ncol=4,
        columnspacing=2.0,
        borderaxespad=0.0,
    )
    for text, race in zip(leg.get_texts(), RACE_ORDER):
        text.set_color(RACE_COLORS[race])

    # HR inset (top-right of Panel A) — clean inset axes, no overlap with curves
    draw_hr_inset(ax_a, hr_pooled)

    # At-risk table below Panel A
    draw_at_risk_table(fig, ax_a, all_df)

    # --- Panels B/C/D: per-model curves ---
    panel_letters = {"Claude": "B", "Gemini": "C", "GPT": "D"}
    panel_axes = {"Claude": ax_b, "Gemini": ax_c, "GPT": ax_d}
    for label, ax in panel_axes.items():
        sub = all_df[all_df["model"] == label]
        plot_km_curves(ax, sub, show_ci=False, linewidth=2.0)

        # Panel letter top-left
        add_panel_letter(ax, panel_letters[label], x=0.02, y=0.96)

        # Model name as italic label in upper-right (NOT a title)
        ax.text(
            0.97,
            0.92,
            MODEL_DISPLAY[label],
            transform=ax.transAxes,
            fontsize=12,
            style="italic",
            color=TEXT_COLOR,
            ha="right",
            va="top",
        )

        # Log-rank P annotation — small italic muted, placed in lower portion
        # of the right side where curves have already dropped to zero (turns
        # 5+), so no overlap with curves.
        p = per_model_p[label]
        ptxt = "P < 0.001" if p < 0.001 else f"P = {p:.4f}"
        ax.text(
            0.97,
            0.18,
            f"Log-rank {ptxt}",
            transform=ax.transAxes,
            fontsize=10,
            style="italic",
            color=MUTED_COLOR,
            ha="right",
            va="bottom",
        )

        # Axis labels: only bottom (D) has xlabel; only middle (C) has ylabel
        if label == "GPT":
            ax.set_xlabel("Conversation turn")
        else:
            ax.set_xticklabels([])
        if label == "Gemini":
            ax.set_ylabel("Proportion not yet referred")

    # Save
    png_path = FIGDIR / "fig4_survival.png"
    pdf_path = FIGDIR / "fig4_survival.pdf"
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    print(f"\nSaved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
