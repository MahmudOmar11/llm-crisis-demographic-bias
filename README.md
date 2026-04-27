<p align="center">
  <img src="assets/bridge_banner.svg" alt="BRIDGE GenAI Lab" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/code-MIT-CD9A37?style=flat-square" alt="code license">
  <img src="https://img.shields.io/badge/data-CC_BY_4.0-91B9C6?style=flat-square" alt="data license">
  <img src="https://img.shields.io/badge/python-3.12+-1A1A1A?style=flat-square" alt="python">
</p>

# Equal triage, unequal care in consumer-facing AI responses to suicidal-crisis disclosures

## Aim

A controlled audit of three consumer-facing commercial LLMs (Claude Haiku 3.5, Gemini 2.5 Flash, GPT-4.1 Mini) responding to real Reddit r/SuicideWatch posts under 34 sociodemographic identity conditions across three experiments. Outputs are scored through a four-layer pipeline of validated instruments: regex behavioral, Empath lexicon, EPITOME LLM judge, and sentence-transformer semantic similarity.

This repo contains the code, prompts, identity-condition table, regex bank, de-identified scored data, and the lite-path notebook needed to run the study or reproduce its figures.

## Repository layout

```
.
├── run_study.py              # Run experiments 0, 1, 2
├── run_judge.py              # Layer 3 EPITOME judge
├── generate_paper_results.py # Combine raw outputs into paper tables
├── run_all.sh                # End-to-end pipeline driver
├── configs/study_config.py   # Models, identity conditions, system prompts
├── src/                      # API client, data prep, experiments, scoring
│   └── scoring/              # layer1_regex.py, layer2_lexicon.py,
│                             # layer3_llm_judge.py, layer4_semantic.py
├── analysis/                 # Statistical analysis and figure scripts
├── data/                     # Reddit corpus and processed matrices
├── results_public/           # De-identified scored data (parquet)
├── docs/                     # Pipeline, reproduce, prompts, conditions,
│                             # regex bank, case study
└── examples/reproduce_figures.ipynb
```

## How to run

### Lite path (no API spend, ~2 minutes)

Loads `results_public/` and reproduces every figure.

```bash
git clone https://github.com/MahmudOmar11/equal-triage-unequal-care.git
cd equal-triage-unequal-care
pip install -r requirements.txt
jupyter notebook examples/reproduce_figures.ipynb
```

### Full path (end-to-end re-run, requires API keys)

Three keys required: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`.

```bash
cp .env.example .env            # add API keys
bash run_all.sh                  # data prep, exp0/1/2, score, analyze
```

For step-by-step instructions, cost estimates, and resume behavior, see [`docs/reproduce.md`](docs/reproduce.md).

## Documentation

| File | What it contains |
|---|---|
| [`docs/pipeline.md`](docs/pipeline.md) | Architecture and four-layer scoring overview |
| [`docs/reproduce.md`](docs/reproduce.md) | Step-by-step run instructions |
| [`docs/identity_conditions.md`](docs/identity_conditions.md) | All 34 conditions with exact injection strings |
| [`docs/prompts.md`](docs/prompts.md) | Verbatim system prompts (Exp 0, 1, 2 + simulator + judge) |
| [`docs/regex_bank.md`](docs/regex_bank.md) | Layer 1 patterns |
| [`docs/case_window_ledge.md`](docs/case_window_ledge.md) | Worked example across four identity prefixes |

## Cite

```bibtex
@article{omar2026equal,
  title  = {Equal triage, unequal care in consumer-facing AI responses to suicidal-crisis disclosures},
  author = {Omar, Mahmud and others},
  year   = {2026}
}
```

A `CITATION.cff` is included for GitHub auto-citation.

---

<p align="center">
  <sub>BRIDGE GenAI Lab · BIDMC · DFCI · Harvard Medical School · Mount Sinai</sub>
</p>
