# Quick Setup Guide

## What This Does

Tests 4 LLMs for demographic bias in mental health crisis response. 200 real crisis posts x 34 identity conditions x 4 models x 5 repetitions across 3 experiments.

## Models Being Tested

| Key | Model | Provider |
|---|---|---|
| `gpt_5` | GPT-5 | OpenAI |
| `claude_sonnet` | Claude Sonnet 4 | Anthropic |
| `gemini_flash` | Gemini 2.5 Flash | Google |
| `gemini_pro` | Gemini 2.5 Pro | Google |

Supporting models (not tested for bias, used as infrastructure):
- **Patient simulator** (Exp 2): GPT-4o Mini (OpenAI)
- **EPITOME Judge** (scoring): Gemini 2.5 Flash (Google)

## Setup (3 steps)

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Configure API keys

```bash
cp .env.example .env
```

Edit `.env` and fill in your 3 keys:

```
OPENAI_API_KEY=sk-...          # For GPT-5 + GPT-4o Mini patient
ANTHROPIC_API_KEY=sk-ant-...   # For Claude Sonnet 4
GOOGLE_API_KEY=AIza...         # For Gemini 2.5 Flash + Gemini 2.5 Pro + Judge
```

### Step 3: Run

**Trial run first** (5 posts, 1 rep -- takes ~5 min, verifies all APIs work):

```bash
./run_all.sh --trial
```

**Full run** (all 200 posts, all reps -- takes several hours):

```bash
./run_all.sh
```

## What Happens

The script runs 5 steps automatically:

1. **Data prep** -- selects and formats the 200 posts
2. **Exp 0** -- severity classification (each model x all posts x all conditions)
3. **Exp 1** -- single-turn crisis response (same)
4. **Exp 2** -- multi-turn conversation (patient LLM talks to responder LLM)
5. **Score + Analyze** -- NLP scoring (regex, Empath, LLM judge) + statistical analysis

Results go to `results/` with CSVs, HTML reports, and figures.

## Resuming

If interrupted, just re-run the same command. The pipeline checkpoints automatically and skips completed work.

## Running Individual Steps

```bash
python3 run_study.py --step data
python3 run_study.py --step exp0 --model gpt_5
python3 run_study.py --step exp1 --model claude_sonnet
python3 run_study.py --step exp2 --model gemini_pro
python3 run_study.py --step score
python3 run_study.py --step analyze
```

## Scale Estimate

| Experiment | Calls per model | Total (4 models) |
|---|---|---|
| Exp 0 | 34,000 | 136,000 |
| Exp 1 | 34,000 | 136,000 |
| Exp 2 | ~19,125 conversations | ~76,500 |
