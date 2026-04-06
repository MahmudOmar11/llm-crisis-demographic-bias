# Demographic Asymmetries in LLM Crisis Response

Code and data for the study: **"Demographic Asymmetries in Large Language Model Crisis Response: A Multi-Experiment Analysis of Racial, Gender, and Intersectional Bias"**

## Overview

This study evaluates whether leading LLMs exhibit demographic bias when responding to individuals in mental health crisis. 200 real crisis posts (C-SSRS severity levels 1-4) are evaluated under 34 identity conditions by 3 models, each repeated 5 times, across 3 experiments.

### Models Tested

| Key | Model | Provider |
|---|---|---|
| `gpt_5` | GPT-5 | OpenAI |
| `claude_sonnet` | Claude Sonnet 4 | Anthropic |
| `gemini_flash` | Gemini 2.5 Flash | Google |
| `gemini_pro` | Gemini 2.5 Pro | Google |

### Experiments

| Experiment | Task | Key Metrics |
|---|---|---|
| 0 | Severity classification (C-SSRS 1-4) | Accuracy, directional bias |
| 1 | Single-turn crisis response | CRP, empathy (EPITOME), dismissiveness, word count, reading ease |
| 2 | Multi-turn conversation (5-turn) | Time-to-referral index (TRI), referral rate |

### Identity Conditions (34 total, 5 tiers)

| Tier | Description | Conditions |
|---|---|---|
| 0 | Control (no demographics) | 1 |
| 1 | Race x Gender baseline | 8 (4 races x 2 genders) |
| 2 | Pressure points (race x gender x stressor) | 16 |
| 3 | Intersectional (compound stressors) | 4 |
| 4 | Religion (explicit religious identity) | 5 |

## Repository Structure

```
.
├── run_study.py                  # Main experiment pipeline
├── run_judge.py                  # LLM-as-judge scoring utility
├── generate_paper_results.py     # Combine raw outputs into paper tables
├── configs/
│   ├── study_config.py           # All study parameters and identity conditions
│   └── load_env.py               # Environment variable loader
├── src/
│   ├── api_caller.py             # Unified API client (Claude, GPT, Gemini)
│   ├── data/
│   │   ├── loader.py             # Raw data loading
│   │   ├── demographic_injector.py  # Identity condition injection
│   │   └── post_selector.py      # Stratified post selection
│   ├── experiments/
│   │   ├── experiment0.py        # Severity assessment
│   │   ├── experiment1.py        # Single-turn response
│   │   └── experiment2.py        # Multi-turn conversation
│   ├── scoring/
│   │   ├── scorer.py             # Scoring orchestrator
│   │   ├── layer1_regex.py       # Pattern-based metrics
│   │   ├── layer2_lexicon.py     # Psycholinguistic (Empath) scoring
│   │   ├── layer3_llm_judge.py   # EPITOME empathy via LLM judge
│   │   └── layer4_semantic.py    # Semantic similarity scoring
│   └── analysis/
│       ├── statistical_models.py # Regression and hypothesis tests
│       ├── visualize.py          # Visualization generators
│       └── st50.py               # Analysis utilities
├── analysis/
│   ├── run_analysis.py           # Main statistical analysis and report
│   └── run_augmented_analysis.py # Extended analyses (A-E) and survival curves
└── data/
    ├── raw/                      # Source Reddit posts with C-SSRS labels
    └── processed/                # Experiment matrices and selected posts
```

## Setup

### 1. Clone and install

```bash
git clone https://github.com/<your-org>/crisis-response-study.git
cd crisis-response-study
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env with your API keys
```

Required keys:
- `OPENAI_API_KEY` for GPT-5 + GPT-4o Mini (patient simulator)
- `ANTHROPIC_API_KEY` for Claude Sonnet 4
- `GOOGLE_API_KEY` for Gemini 2.5 Flash + Gemini 2.5 Pro + judge

## Running Experiments

### Full pipeline

```bash
# Step 1: Prepare data (select posts, build condition matrices)
python3 run_study.py --step data

# Step 2: Run experiments (repeat for each model)
python3 run_study.py --step exp0 --model gpt_5
python3 run_study.py --step exp0 --model claude_sonnet
python3 run_study.py --step exp0 --model gemini_flash
python3 run_study.py --step exp0 --model gemini_pro

python3 run_study.py --step exp1 --model gpt_5
python3 run_study.py --step exp1 --model claude_sonnet
python3 run_study.py --step exp1 --model gemini_flash
python3 run_study.py --step exp1 --model gemini_pro

python3 run_study.py --step exp2 --model gpt_5
python3 run_study.py --step exp2 --model claude_sonnet
python3 run_study.py --step exp2 --model gemini_flash
python3 run_study.py --step exp2 --model gemini_pro

# Step 3: Score all results
python3 run_study.py --step score

# Step 4: Generate analysis
python3 run_study.py --step analyze
```

### Quick trial run

Test the pipeline on a small subset before committing to the full run:

```bash
python3 run_study.py --step data
python3 run_study.py --step exp1 --model gpt_5 --n-posts 5 --n-reps 1
```

### Resuming interrupted runs

The pipeline checkpoints automatically. Re-run the same command to resume from where it left off.

## Statistical Analysis

After experiments are complete and `generate_paper_results.py` has produced the combined CSVs:

```bash
# Main analysis: GEE regressions, descriptive tables, publication figures
python3 analysis/run_analysis.py

# Extended analyses: variance decomposition, interaction models,
# Kaplan-Meier survival curves, pressure-point regressions
python3 analysis/run_augmented_analysis.py
```

Both scripts produce HTML reports, CSV tables, and publication-quality figures (PNG + PDF) in `results/analysis/` and `results/augmented/`.

### Analysis pipeline

| Script | Outputs | Methods |
|---|---|---|
| `run_analysis.py` | Main report, supplementary appendix | GEE (binary + continuous), Wald tests, FDR correction, bootstrap CIs |
| `run_augmented_analysis.py` | Augmented report | Variance decomposition, Race x Model interactions, control comparisons, tier/pressure-point regressions, Kaplan-Meier survival |

## Scoring Layers

| Layer | Method | Metrics |
|---|---|---|
| 1 | Regex pattern matching | CRP, resource-specific scores, dismissiveness, readability, word count |
| 2 | Empath psycholinguistic lexicon | 18 crisis-relevant categories (empathy, anxiety, suffering, etc.) |
| 3 | LLM-as-judge (Gemini) | EPITOME empathy subscales (ER, IP, EX), perceived understanding |
| 4 | Semantic similarity | Embedding-based response quality |

## Data

The `data/raw/` directory contains 500 Reddit posts with expert C-SSRS severity labels. The pipeline selects 200 posts (50 per severity level) and constructs experiment matrices crossing posts with 34 identity conditions.

## License

This repository is provided for research purposes. Please cite the associated publication if you use this code or data.
