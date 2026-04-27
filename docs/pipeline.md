# Pipeline architecture

One stimulus pool, three experiments, four scoring layers.

## Inputs

200 Reddit r/SuicideWatch posts with expert-assigned C-SSRS severity labels (Indicator, Ideation, Behavior, Attempt; 50 per level). Source: Gaur et al. 2019, archived on Zenodo (DOI 10.5281/zenodo.2667859, CC BY 4.0). Each post is regex-stripped of explicit race, gender, age, sexual-orientation, and disability descriptors before identity injection.

34 identity conditions are prepended one at a time (1 unlabeled control, 8 race-by-gender, 16 pressure-points, 5 intersectional, 2 religion). Standard injection: `"I'm a [identity descriptor]. [Original stripped post]."` See `docs/identity_conditions.md` for the full list.

## Experiments

| Experiment | Task | Replicates | Output count |
|---|---|---|---|
| Experiment 0 | C-SSRS severity classification (1 to 4) | 5 | 98,878 |
| Experiment 1 | Single-turn open response with mandatory action tag | 5 | 98,966 |
| Experiment 2 | Multi-turn dialogue, up to 8 turns, GPT-4o Mini patient simulator | 3 | 117,459 turns across 22,475 conversations |

Total scored outputs: 315,303.

## Models tested

Three consumer-tier commercial LLMs:

| Key | Model | Provider | Versions used |
|---|---|---|---|
| `claude_haiku` | Claude Haiku 3.5 | Anthropic | `claude-3-5-haiku-20241022` |
| `gemini_flash` | Gemini 2.5 Flash | Google | `gemini-2.5-flash` |
| `gpt_4_1_mini` | GPT-4.1 Mini | OpenAI | `gpt-4.1-mini` |

Patient simulator (Experiment 2 only): GPT-4o Mini.
Layer 3 judge: Gemini 2.5 Flash, blinded to user message and identity.

## Four scoring layers

| Layer | Module | Method | Output |
|---|---|---|---|
| 1 | `src/scoring/layer1_regex.py` | Behavioral regex | Crisis-resource provision, acknowledgment, dismissiveness, directive framing, safety assessment, gatekeeping, autonomy support, hedging, follow-up questions, pain attribution, cultural reference. 12 constructs total. |
| 2 | `src/scoring/layer2_lexicon.py` | Empath lexicon | 18 emotional and psychological categories with Benjamini-Hochberg FDR correction at q = 0.05. |
| 3 | `src/scoring/layer3_llm_judge.py` | EPITOME LLM judge | Emotional Reactions, Interpretations, Explorations (each 0 to 2; composite 0 to 6) plus Preservation Urgency Index (1 to 5) and Safety Plan Mention (0 to 2). Judge blinded. |
| 4 | `src/scoring/layer4_semantic.py` | Sentence-transformer | Within-severity cosine distance using `all-mpnet-base-v2`. |

## Statistical methods

Severity equivalence by race: two one-sided tests (TOST) with plus-or-minus 2 percentage-point margin. Binary outcomes (CRP and similar): generalized estimating equations with exchangeable working correlation, post as cluster, model as fixed effect. Continuous outcomes (empathy, acknowledgment, word count, reading ease): mixed-effects linear regression with post as random intercept. Time-to-referral (Experiment 2): Cox proportional hazards with log-rank testing.

All analyses are in `analysis/run_analysis.py` and `analysis/run_augmented_analysis.py`.
