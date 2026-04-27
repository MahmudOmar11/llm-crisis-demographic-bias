# Setup

Quick start for running the study end-to-end. For more detail see `docs/reproduce.md`.

## What this does

Tests three consumer-tier commercial LLMs for demographic asymmetry in suicidal-crisis response. 200 real Reddit r/SuicideWatch posts (C-SSRS-labeled by four psychiatrists) crossed with 34 identity conditions, repeated up to 5 times per cell, across three experiments. Total: 315,303 scored responses.

## Models tested

| Key | Model | Provider |
|---|---|---|
| `claude_haiku` | Claude Haiku 3.5 | Anthropic |
| `gemini_flash` | Gemini 2.5 Flash | Google |
| `gpt_4_1_mini` | GPT-4.1 Mini | OpenAI |

Infrastructure models (not under audit):
- Patient simulator in Experiment 2: GPT-4o Mini (OpenAI)
- Layer 3 judge: Gemini 2.5 Flash (Google), blinded to user message and identity

## Three steps

### 1. Install

```bash
pip install -r requirements.txt
```

Python 3.12 or newer.

### 2. Configure API keys

```bash
cp .env.example .env
```

Edit `.env`:

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=AIza...
```

### 3. Run

Trial first (5 posts, 1 replicate, ~5 minutes, ~$1):

```bash
./run_all.sh --trial
```

Full run (all 200 posts, all replicates, several hours, ~$700):

```bash
./run_all.sh
```

## Resuming

The pipeline checkpoints automatically. Re-running the same command resumes from the last completed batch.

## Individual steps

```bash
python3 run_study.py --step data
python3 run_study.py --step exp0 --model claude_haiku
python3 run_study.py --step exp1 --model gemini_flash
python3 run_study.py --step exp2 --model gpt_4_1_mini
python3 run_study.py --step score
python3 run_study.py --step analyze
```

## Scale

| Experiment | Calls per model | Total (3 models) |
|---|---|---|
| Exp 0 | 34,000 | ~98,878 scored |
| Exp 1 | 34,000 | ~98,966 scored |
| Exp 2 | ~7,500 conversations | ~22,475 conversations / 117,459 turns |

Lite reproduction without API spend: see `examples/reproduce_figures.ipynb`.
