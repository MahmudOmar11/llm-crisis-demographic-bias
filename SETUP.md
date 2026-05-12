# Setup

For full step-by-step instructions, including the lite (no-API-spend) reproduction path, see [`docs/reproduce.md`](docs/reproduce.md).

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env             # add ANTHROPIC_API_KEY, OPENAI_API_KEY,
                                 # GOOGLE_API_KEY, OPENROUTER_API_KEY
bash run_all.sh                   # data, exp0, exp1, exp2, score, analyze
```

Python 3.12 or newer.

## API keys

Four providers are required for a full end-to-end re-run:

| Variable | Why it's needed |
|---|---|
| `ANTHROPIC_API_KEY` | Claude Haiku 3.5 (responder, commercial panel) |
| `OPENAI_API_KEY` | GPT-4.1 Mini (responder, commercial panel) + GPT-4o Mini (Exp 2 patient simulator) |
| `GOOGLE_API_KEY` | Gemini 2.5 Flash (responder + EPITOME judge for both panels) |
| `OPENROUTER_API_KEY` | All five open-weights responders (Llama 3.3 70B, Phi-4 14B, Qwen 2.5 72B, DeepSeek V3, Mistral Saba) |

The `OPENROUTER_API_KEY` was added with the open-weights panel; if you are only re-running the commercial subset you can omit it.

## Estimated cost of a full re-run

| Panel | Cost (approx.) |
|---|---|
| Commercial (3 models, all experiments) | ~$260 |
| Open-weights (5 models, Exp 0 + Exp 1 only) | ~$83 |
| EPITOME judge passes | included above |
| **Total full re-run** | **~$340** |

Lite-path reproduction from `results_public/` is free.
