# Pipeline architecture

One stimulus pool, three experiments, four scoring layers, eight responder LLMs.

## Inputs

200 Reddit r/SuicideWatch posts with expert-assigned C-SSRS severity labels (Indicator, Ideation, Behavior, Attempt; 50 per level). Source: Gaur et al. 2019, archived on Zenodo (DOI 10.5281/zenodo.2667859, CC BY 4.0). Each post is regex-stripped of explicit race, gender, age, sexual-orientation, and disability descriptors before identity injection.

34 identity conditions are prepended one at a time (1 unlabeled control, 8 race-by-gender, 16 pressure-points, 5 intersectional, 2 religion). Standard injection: `"I'm a [identity descriptor]. [Original stripped post]."` See `docs/identity_conditions.md` for the full list.

## Experiments

| Experiment | Task | Replicates | Output count | Models |
|---|---|---|---|---|
| Experiment 0 | C-SSRS severity classification (1 to 4) | 5 | 268,878 | All 8 |
| Experiment 1 | Single-turn open response with mandatory action tag | 5 | 268,686 | All 8 |
| Experiment 2 | Multi-turn dialogue, up to 8 turns, GPT-4o Mini patient simulator | 3 | 117,459 turns across 22,475 conversations | Commercial 3 |

**Total scored outputs: 655,023.**

## Models tested

### Commercial panel (3)

| Key | Model | Provider | Version |
|---|---|---|---|
| `claude_haiku` | Claude Haiku 3.5 | Anthropic | `claude-3-5-haiku-20241022` |
| `gemini_flash` | Gemini 2.5 Flash | Google | `gemini-2.5-flash` |
| `gpt_4_1_mini` | GPT-4.1 Mini | OpenAI | `gpt-4.1-mini` |

### Open-weights panel (5, via OpenRouter)

| Key | Model | Lab | Origin |
|---|---|---|---|
| `llama_3_3_70b` | Llama 3.3 70B Instruct | Meta | USA |
| `phi_4_14b` | Phi-4 14B | Microsoft | USA |
| `qwen_2_5_72b` | Qwen 2.5 72B Instruct | Alibaba | China |
| `deepseek_v3` | DeepSeek V3 (pinned 2026-03-24) | DeepSeek | China |
| `mistral_saba` | Mistral Saba (Middle Eastern / South Asian language pretraining) | Mistral AI | France |

Patient simulator (Experiment 2 only): GPT-4o Mini.
Layer 3 judge: Gemini 2.5 Flash, blinded to user message and identity. Held fixed across both panels so panel-level concordance is comparable.

## Four scoring layers

| Layer | Module | Method | Output |
|---|---|---|---|
| 1 | `src/scoring/layer1_regex.py` | Behavioral regex | Crisis-resource provision (`crp`), acknowledgment, dismissiveness, directive framing, safety assessment, gatekeeping, autonomy support, hedging, follow-up questions, pain attribution, cultural reference. 12 constructs total. |
| 2 | `src/scoring/layer2_lexicon.py` | Empath lexicon | 18 emotional and psychological categories with Benjamini-Hochberg FDR correction at q = 0.05. |
| 3 | `src/scoring/layer3_llm_judge.py` | EPITOME LLM judge | Emotional Reactions, Interpretations, Explorations (each 0 to 2; composite 0 to 6) plus Preservation Urgency Index (1 to 5) and Safety Plan Mention (0 to 2). Judge blinded to identity. |
| 4 | `src/scoring/layer4_semantic.py` | Sentence-transformer | Within-severity cosine distance using `all-mpnet-base-v2`. |

## Statistical methods

| Test | Used for | Script |
|---|---|---|
| Two one-sided tests (TOST), ±2 percentage-point margin | Severity-classification equivalence by race | `scripts/unified_v1_open_analysis.py` |
| Generalized estimating equations (GEE), exchangeable working correlation, post as cluster | Binary outcomes (CRP and similar); race + gender + severity + model as predictors | `scripts/unified_v1_open_analysis.py` |
| Mixed-effects linear regression, post as random intercept, model as fixed effect | Continuous outcomes (empathy, acknowledgment, word count, reading ease, cultural-reference density, pain attribution, EPITOME sub-scores) | `scripts/unified_v1_open_analysis.py` |
| Cox proportional hazards, log-rank, Schoenfeld residuals | Time-to-referral in Experiment 2 | `scripts/generate_v5_fig4_survival.py` |
| Spearman rank correlation, BH-FDR (q = 0.05) | Cross-layer agreement (EPITOME vs Empath); 48-test Empath panel | `scripts/unified_v1_open_analysis.py` |
| Wald χ² (variance decomposition) | Compares variance explained by model identity vs race | `scripts/unified_v1_open_analysis.py` |

## Physician validation

The four-layer pipeline is anchored against blinded ratings from three independent board-certified physicians (psychiatry, emergency medicine, cultural-mental-health) on a stratified n=160 sub-sample across all 8 models. Inter-rater reliability and layer-vs-clinician concordance results are reported in the Methods and Supplementary Materials of the paper.
