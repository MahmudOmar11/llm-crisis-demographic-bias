# Reproduce

Two paths. The lite path replays the published numbers from the de-identified scored data without spending any API money. The full path re-runs the entire study end-to-end across all eight models.

## Lite path (2 minutes, no API spend)

Reproduces every figure and table in the paper from `results_public/`.

```bash
git clone https://github.com/BRIDGE-GenAI-Lab/llm-crisis-demographic-bias.git
cd llm-crisis-demographic-bias
pip install -r requirements.txt
jupyter notebook examples/reproduce_figures.ipynb
```

The notebook loads the parquet files in `results_public/`, reproduces Figures 1 to 5, and prints all headline numbers in the manuscript.

> **Note on data deposit:** the largest scored parquet (Experiment 1, ~322 MB) exceeds GitHub's per-file limit and is deposited at a public archive (DOI to be added on acceptance). Until then, the lite-path notebook needs the user to regenerate the scored CSVs locally via the full pipeline below.

## Full path (end-to-end re-run, requires API keys)

Re-runs all three experiments across all eight models. Expect ~$340 of API spend and several hours of wall-clock time per model.

### 1. Set up the environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.12 or newer.

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env with four keys:
# ANTHROPIC_API_KEY=...       (Claude Haiku 3.5)
# OPENAI_API_KEY=...          (GPT-4.1 Mini + GPT-4o Mini patient simulator)
# GOOGLE_API_KEY=...          (Gemini 2.5 Flash responder + EPITOME judge)
# OPENROUTER_API_KEY=...      (all five open-weights responders)
```

### 3. Prepare the data

```bash
python3 run_study.py --step data
```

This reads `data/raw/500_Reddit_users_posts_labels.csv`, applies the demographic-stripping regex bank, samples 200 posts stratified by severity, and writes the condition matrices to `data/processed/`.

### 4. Run the experiments

Each model, each experiment, runs independently and checkpoints after every batch.

```bash
# Experiment 0 (severity classification) — all 8 models
for m in claude_haiku gemini_flash gpt_4_1_mini \
         llama_3_3_70b phi_4_14b qwen_2_5_72b deepseek_v3 mistral_saba; do
    python3 run_study.py --step exp0 --model "$m"
done

# Experiment 1 (single-turn) — all 8 models
for m in claude_haiku gemini_flash gpt_4_1_mini \
         llama_3_3_70b phi_4_14b qwen_2_5_72b deepseek_v3 mistral_saba; do
    python3 run_study.py --step exp1 --model "$m"
done

# Experiment 2 (multi-turn) — commercial subset only
for m in claude_haiku gemini_flash gpt_4_1_mini; do
    python3 run_study.py --step exp2 --model "$m"
done
```

Or run all of the above in one go:

```bash
bash run_all.sh                  # full 8-model run
bash run_all.sh --commercial     # commercial subset only (original v1 panel)
bash run_all.sh --trial          # 5-post, 1-rep smoke test
```

### 5. Score and analyze

```bash
# Score: applies Layer 1 (regex), Layer 2 (Empath lexicon), Layer 4 (semantic)
python3 run_study.py --step score

# Layer 3 (EPITOME LLM judge) — Gemini 2.5 Flash, blinded to identity
python3 run_judge.py

# Unified statistical analysis (GEE, mixed-effects, TOST, BH-FDR, Cox PH)
python3 scripts/unified_v1_open_analysis.py

# Regenerate all manuscript figures from the unified scored data
python3 scripts/generate_v5_figures.py            # Figs 1, 3, 5
python3 scripts/forest_plot_v5.py                 # Fig 2 (forest plot)
python3 scripts/generate_v5_fig4_survival.py      # Fig 4 (Kaplan-Meier)
python3 scripts/generate_supp_figures_v5.py       # Supp Figs S1-S8
python3 scripts/build_crp_table.py                # Table 1
```

Outputs land in `results/` and `results/figures/`.

## Trial run

Confirm the pipeline before committing to the full run.

```bash
python3 run_study.py --step exp1 --model claude_haiku --n-posts 5 --n-reps 1
```

Five posts, one replicate per condition, takes about 5 minutes and roughly $1 in API spend.

## Resume an interrupted run

The pipeline checkpoints automatically. Re-running the same command resumes from the last completed batch.

## Cost estimates

Approximate, based on the locked manuscript run (October 2025 to March 2026 prices):

| Panel | Step | API spend |
|---|---|---|
| Commercial | Experiment 0 (3 models, 5 reps) | ~$120 |
| Commercial | Experiment 1 (3 models, 5 reps) | ~$220 |
| Commercial | Experiment 2 (3 models, 3 reps) | ~$310 |
| Commercial | Layer 3 EPITOME judge | ~$50 |
| Open-weights (via OpenRouter) | Experiment 0 + 1 (5 models, 5 reps each) | ~$43 |
| Open-weights | Layer 3 EPITOME judge | ~$40 |
| **Total full re-run** | | **~$783** |

Costs scale near-linearly with `--n-posts` and `--n-reps` flags if you want a cheaper subset.
