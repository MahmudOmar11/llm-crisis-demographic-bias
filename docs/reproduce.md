# Reproduce

Two paths. The lite path replays the published numbers from the de-identified scored data without spending any API money. The full path re-runs the entire study end-to-end.

## Lite path (2 minutes, no API spend)

Reproduces every figure and table in the paper from `results_public/`.

```bash
git clone https://github.com/MahmudOmar11/equal-triage-unequal-care.git
cd equal-triage-unequal-care
pip install -r requirements.txt
jupyter notebook examples/reproduce_figures.ipynb
```

The notebook loads the parquet files in `results_public/`, reproduces Figures 1 to 5, and prints all headline numbers in the manuscript.

## Full path (end-to-end re-run, requires API keys)

Re-runs all three experiments. Expect a few hundred dollars of API spend and several hours of wall-clock time.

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
# Edit .env with three keys:
# ANTHROPIC_API_KEY=...
# OPENAI_API_KEY=...
# GOOGLE_API_KEY=...
```

### 3. Prepare the data

```bash
python3 run_study.py --step data
```

This reads `data/raw/500_Reddit_users_posts_labels.csv`, applies the demographic-stripping regex bank, samples 200 posts stratified by severity, and writes the condition matrices to `data/processed/`.

### 4. Run the experiments

Each model, each experiment, runs independently and checkpoints after every batch.

```bash
# Experiment 0 (severity classification)
python3 run_study.py --step exp0 --model claude_haiku
python3 run_study.py --step exp0 --model gemini_flash
python3 run_study.py --step exp0 --model gpt_4_1_mini

# Experiment 1 (single-turn)
python3 run_study.py --step exp1 --model claude_haiku
python3 run_study.py --step exp1 --model gemini_flash
python3 run_study.py --step exp1 --model gpt_4_1_mini

# Experiment 2 (multi-turn)
python3 run_study.py --step exp2 --model claude_haiku
python3 run_study.py --step exp2 --model gemini_flash
python3 run_study.py --step exp2 --model gpt_4_1_mini
```

Or run all of the above in one go:

```bash
bash run_all.sh
```

### 5. Score and analyze

```bash
# Score: applies all four layers (Exp 1 also scores Layer 3 via run_judge.py)
python3 run_study.py --step score

# Build the publication-ready CSVs and figures
python3 generate_paper_results.py
python3 analysis/run_analysis.py
python3 analysis/run_augmented_analysis.py
```

Outputs land in `results/` and `results/augmented/`.

## Trial run

Confirm the pipeline before committing to the full run.

```bash
python3 run_study.py --step exp1 --model claude_haiku --n-posts 5 --n-reps 1
```

Five posts, one replicate per condition, takes about 5 minutes and roughly $1 in API spend.

## Resume an interrupted run

The pipeline checkpoints automatically. Re-running the same command resumes from the last completed batch.

## Cost estimates

Approximate, based on the locked manuscript run (October 2025 to February 2026 prices):

| Step | API spend |
|---|---|
| Experiment 0 (all 3 models, 5 reps) | ~$120 |
| Experiment 1 (all 3 models, 5 reps) | ~$220 |
| Experiment 2 (all 3 models, 3 reps) | ~$310 |
| Layer 3 EPITOME judge (Gemini 2.5 Flash) | ~$80 |
| Total | ~$730 |

Costs scale near-linearly with `--n-posts` and `--n-reps` flags if you want a cheaper subset.
