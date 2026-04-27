# Setup

For the full step-by-step instructions, including the lite (no-API-spend) reproduction path, see [`docs/reproduce.md`](docs/reproduce.md).

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env             # add ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY
bash run_all.sh                   # data, exp0, exp1, exp2, score, analyze
```

Python 3.12 or newer.
