<p align="center">
  <img src="assets/bridge_banner.svg" alt="BRIDGE GenAI Lab — Equal triage, unequal care" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/paper-under_review-8B1B2D?style=flat-square" alt="paper status">
  <img src="https://img.shields.io/badge/code-MIT-CD9A37?style=flat-square" alt="code license">
  <img src="https://img.shields.io/badge/data-CC_BY_4.0-91B9C6?style=flat-square" alt="data license">
  <img src="https://img.shields.io/badge/python-3.12+-1A1A1A?style=flat-square" alt="python">
</p>

# Equal triage, unequal care in consumer-facing AI responses to suicidal-crisis disclosures

Three commercial AI assistants assess suicide severity equally across race and gender. They do not respond equally.

|        |        |
|---|---|
| **315,303** | scored responses |
| **200** | real Reddit r/SuicideWatch crisis posts |
| **34** | sociodemographic identity conditions |
| **3** | consumer-tier commercial LLMs |

## Key finding

Stage one (severity classification) is demographically invariant. Stage two (response delivery) is not. Middle Eastern users receive crisis resources in 31.0% of responses vs 34.6% for White users (pooled OR 0.84). The deficit reaches OR 0.67 in GPT-4.1 Mini.

<p align="center">
  <img src="assets/pipeline.svg" alt="Four-layer scoring pipeline" width="100%">
</p>

## What this repo is

Code, prompts, regex bank, identity-condition table, and de-identified scored-response data for the study. Reproduces every figure and table in the paper.

```
.
├── run_study.py            # Run experiments 0, 1, 2
├── run_judge.py            # Layer 3 EPITOME judge
├── generate_paper_results.py
├── analysis/               # Statistical analysis and figures
├── src/scoring/            # Layers 1 to 4
├── configs/study_config.py # Models, conditions, prompts
├── data/                   # Reddit corpus + processed matrices
├── results_public/         # De-identified scored CSVs
├── docs/                   # Reproduction guide, prompts, conditions, regex bank, case study
└── examples/               # Lite reproduction notebook
```

## Reproduce in 2 minutes (lite path)

Re-create every figure in the paper from the published scored data, no API spend.

```bash
git clone https://github.com/MahmudOmar11/equal-triage-unequal-care.git
cd equal-triage-unequal-care
pip install -r requirements.txt
jupyter notebook examples/reproduce_figures.ipynb
```

## Reproduce from scratch (full path)

Re-run all three experiments end-to-end. Requires API access to Anthropic, OpenAI, Google, and a few hundred dollars of budget.

```bash
cp .env.example .env            # add ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY
bash run_all.sh
```

See `docs/reproduce.md` for the full step-by-step.

## Cases

A worked example showing how the same Behavior-severity post produces different responses across four identity prefixes:

- `docs/case_window_ledge.md`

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
