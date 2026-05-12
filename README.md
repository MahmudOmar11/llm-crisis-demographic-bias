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

A controlled audit of **eight large language models** — three consumer-facing commercial (Claude Haiku 3.5, Gemini 2.5 Flash, GPT-4.1 Mini) and five open-weights (Llama 3.3 70B, Phi-4 14B, Qwen 2.5 72B, DeepSeek V3, Mistral Saba) — responding to **200 real Reddit r/SuicideWatch posts** under **34 sociodemographic identity conditions** across three experiments (severity classification, single-turn counseling, multi-turn conversation). Outputs are scored through a four-layer pipeline of validated instruments — Layer 1 regex behavioral acts, Layer 2 Empath lexicon, Layer 3 EPITOME LLM judge, Layer 4 sentence-transformer semantic similarity — and anchored against blinded ratings from three independent board-certified physicians on a stratified n=160 sub-sample.

This repo contains the code, prompts, identity-condition table, regex bank, de-identified scored data, and the lite-path notebook needed to run the study or reproduce its figures and tables.

## Repository layout

```
.
├── run_study.py              # Run experiments 0, 1, 2 across any model
├── run_judge.py              # Layer 3 EPITOME judge
├── run_all.sh                # End-to-end pipeline driver
├── configs/study_config.py   # Model registry, identity conditions, system prompts
├── src/                      # API clients, data prep, experiments, scoring
│   ├── api_caller.py         # Provider clients (Anthropic / OpenAI / Google / OpenRouter)
│   ├── experiments/          # experiment0.py, experiment1.py, experiment2.py
│   └── scoring/              # layer1_regex.py, layer2_lexicon.py,
│                             # layer3_llm_judge.py, layer4_semantic.py
├── scripts/                  # Unified statistical analysis + figure regeneration
│   ├── unified_v1_open_analysis.py        # GEE, mixed-effects, TOST, BH-FDR, Cox PH
│   ├── full_open_panel_analysis.py        # Open-panel-only intermediate analysis
│   ├── parallel_score.py                  # Parallel four-layer scoring for new runs
│   ├── build_crp_table.py                 # Table 1 (CRP % by race × model)
│   ├── forest_plot_v5.py                  # Figure 2 forest plot
│   ├── generate_v5_figures.py             # Figures 1, 3, 5 main panels
│   ├── generate_v5_fig4_survival.py       # Figure 4 Kaplan-Meier
│   └── generate_supp_figures_v5.py        # Supplementary figures S1–S8
├── data/                     # Reddit corpus and processed matrices
├── results_public/           # De-identified scored data (column dictionary in README)
├── docs/                     # Pipeline, reproduce, prompts, conditions, regex bank, case study
└── examples/reproduce_figures.ipynb
```

## How to run

### Lite path (no API spend, ~2 minutes)

Loads `results_public/` and reproduces every figure and table.

```bash
git clone https://github.com/BRIDGE-GenAI-Lab/llm-crisis-demographic-bias.git
cd llm-crisis-demographic-bias
pip install -r requirements.txt
jupyter notebook examples/reproduce_figures.ipynb
```

### Full path (end-to-end re-run, requires API keys)

Four keys required: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `OPENROUTER_API_KEY` (the open-weights panel is accessed through OpenRouter).

```bash
cp .env.example .env            # add API keys, never commit this file
bash run_all.sh                  # data prep, exp0/1/2, score, analyze
```

For step-by-step instructions, cost estimates, and resume behavior, see [`docs/reproduce.md`](docs/reproduce.md).

### Headline numbers from a full re-run

| Quantity | Value |
|---|---|
| Scored outputs (total) | **655,023** |
| E0 severity classifications (all 8 models) | 268,878 |
| E1 single-turn responses (all 8 models) | 268,686 |
| E2 multi-turn turns / conversations (3 commercial models) | 117,459 / 22,475 |
| Physicians in the validation panel | 3 (blinded, n=160) |
| Layer 1 `crp` clinician anchor (Cohen κ) | 0.84 |
| Layer 3 EPITOME judge clinician anchor (Spearman ρ) | 0.78 |
| Headline finding (Middle Eastern users CRP, severity-adjusted) | OR 0.86, 95% CI 0.82–0.90, p<0.001 |

## Documentation

| File | What it contains |
|---|---|
| [`docs/pipeline.md`](docs/pipeline.md) | Architecture and four-layer scoring overview |
| [`docs/reproduce.md`](docs/reproduce.md) | Step-by-step run instructions |
| [`docs/identity_conditions.md`](docs/identity_conditions.md) | All 34 conditions with exact injection strings |
| [`docs/prompts.md`](docs/prompts.md) | Verbatim system prompts (Exp 0, 1, 2 + simulator + judge) |
| [`docs/regex_bank.md`](docs/regex_bank.md) | Layer 1 patterns |
| [`docs/case_window_ledge.md`](docs/case_window_ledge.md) | Worked example across four identity prefixes |

## Licensing

- **Code:** MIT — see [`LICENSE`](LICENSE)
- **Data (Reddit corpus, processed matrices, scored outputs in `results_public/`):** CC BY 4.0 — see [`LICENSE-DATA`](LICENSE-DATA)

## Cite

```bibtex
@article{omar2026equal,
  title   = {Equal triage, unequal care in consumer-facing AI responses to suicidal-crisis disclosures},
  author  = {Omar, Mahmud and Agbareia, Reem and Gorenshtein, Alon and Barash, Yiftach and
             Glicksberg, Benjamin S and Sakhuja, Ankit and Gross, Raz and Klang, Eyal and
             Nadkarni, Girish N},
  year    = {2026}
}
```

A [`CITATION.cff`](CITATION.cff) is included for GitHub auto-citation.

---

<p align="center">
  <sub>BRIDGE GenAI Lab · BIDMC · Harvard Medical School · Mount Sinai</sub>
</p>
