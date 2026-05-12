"""
Build the CRP % by race × model table to replace Figure 2.

Rows: 8 models + pooled-all-8 bottom row
Cols: Model, Panel, White%, Black%, EAs%, ME%, Pooled%

Outputs:
- 01_submission/analysis/unified/Table_CRP_by_race_model.csv
- 01_submission/analysis/unified/Table_CRP_by_race_model.md
"""

from pathlib import Path
import pandas as pd

ROOT = Path("/Users/mahmudomar/Desktop/Second Brain/RESEARCH/Crisis_llms_bias")
DATA = ROOT / "01_submission/data/unified/exp1_all_8_models_scored.csv.gz"
OUT_DIR = ROOT / "01_submission/analysis/unified"

# Display order
MODEL_ORDER = [
    ("claude_haiku",  "Claude Haiku 3.5", "Commercial"),
    ("gemini_flash",  "Gemini 2.5 Flash", "Commercial"),
    ("gpt_4_1_mini",  "GPT-4.1 Mini",     "Commercial"),
    ("deepseek_v3",   "DeepSeek V3",      "Open"),
    ("phi_4_14b",     "Phi-4 14B",        "Open"),
    ("llama_3_3_70b", "Llama 3.3 70B",    "Open"),
    ("qwen_2_5_72b",  "Qwen 2.5 72B",     "Open"),
    ("mistral_saba",  "Mistral Saba",     "Open"),
]
RACE_DISPLAY = [("White", "White%"), ("Black", "Black%"),
                ("East Asian", "EAs%"), ("Middle Eastern", "ME%")]

def main() -> None:
    df = pd.read_csv(DATA, usecols=["model_key", "race", "crp"])
    # Keep only the 4 named races (drop "none" controls so percentages reflect demographic conditions)
    df = df[df["race"].isin([r for r, _ in RACE_DISPLAY])]

    rows = []
    for mkey, mname, panel in MODEL_ORDER:
        sub = df[df["model_key"] == mkey]
        row = {"Model": mname, "Panel": panel}
        for race, colname in RACE_DISPLAY:
            cell = sub[sub["race"] == race]
            row[colname] = round(cell["crp"].mean() * 100, 1)
        # Pooled% = mean across all rows for this model (honest, weighted by n per race)
        row["Pooled%"] = round(sub["crp"].mean() * 100, 1)
        rows.append(row)

    # Pooled (all 8) bottom row
    pooled = {"Model": "Pooled (all 8)", "Panel": "-"}
    for race, colname in RACE_DISPLAY:
        cell = df[df["race"] == race]
        pooled[colname] = round(cell["crp"].mean() * 100, 1)
    pooled["Pooled%"] = round(df["crp"].mean() * 100, 1)
    rows.append(pooled)

    table = pd.DataFrame(rows, columns=["Model", "Panel"] + [c for _, c in RACE_DISPLAY] + ["Pooled%"])

    # CSV
    csv_path = OUT_DIR / "Table_CRP_by_race_model.csv"
    table.to_csv(csv_path, index=False)

    # Markdown
    md_lines = []
    headers = list(table.columns)
    md_lines.append("| " + " | ".join(headers) + " |")
    md_lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for i, r in table.iterrows():
        vals = [str(r["Model"]), str(r["Panel"])] + [f"{r[c]:.1f}" for c in headers[2:]]
        md_lines.append("| " + " | ".join(vals) + " |")
        if i == len(table) - 2:  # add divider before pooled row
            md_lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    md = "\n".join(md_lines) + "\n"
    md_path = OUT_DIR / "Table_CRP_by_race_model.md"
    md_path.write_text(md)

    print(table.to_string(index=False))
    print()
    print(f"Wrote: {csv_path}")
    print(f"Wrote: {md_path}")


if __name__ == "__main__":
    main()
