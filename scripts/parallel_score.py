"""
Parallel scoring script — runs Layer 3 (LLM judge) on Saba and Qwen
simultaneously via asyncio.gather. Each gets its own RateLimiter, so
the aggregate hitting OpenRouter is ~2× single-file rate.

Usage:
    python3 scripts/parallel_score.py
"""

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import configs.load_env  # noqa
import pandas as pd
from src.scoring.layer3_llm_judge import score_layer3_async
from src.scoring.layer2_lexicon import score_layer2_batch

TARGETS = [
    {
        "label": "saba",
        "csv": PROJECT_ROOT / "results/exp1/exp1_mistralai_mistral-saba_20260509_165656.csv",
        "scored_out": PROJECT_ROOT / "results/exp1/exp1_mistralai_mistral-saba_20260509_165656_scored.csv",
        "checkpoint": PROJECT_ROOT / "results/exp1/exp1_mistralai_mistral-saba_20260509_165656_judge_checkpoint.jsonl",
    },
    {
        "label": "qwen",
        "csv": PROJECT_ROOT / "results/exp1/exp1_qwen_qwen-2.5-72b-instruct_20260509_185020.csv",
        "scored_out": PROJECT_ROOT / "results/exp1/exp1_qwen_qwen-2.5-72b-instruct_20260509_185020_scored.csv",
        "checkpoint": PROJECT_ROOT / "results/exp1/exp1_qwen_qwen-2.5-72b-instruct_20260509_185020_judge_checkpoint.jsonl",
    },
]


async def score_one(target: dict, max_concurrent: int, calls_per_minute: int):
    label = target["label"]
    print(f"[{label}] Loading {target['csv'].name}...")
    df = pd.read_csv(target["csv"], low_memory=False)
    print(f"[{label}] {len(df):,} rows loaded")

    # Layer 2 (Empath) — instant, local. Skip if already done.
    if "empath_sympathy" not in df.columns:
        print(f"[{label}] Running Layer 2 Empath lexicon scoring...")
        df = score_layer2_batch(df, text_col="response_text")
    else:
        print(f"[{label}] Layer 2 already present.")

    # Layer 3 — LLM judge via OpenRouter. Resumes from checkpoint if present.
    print(f"[{label}] Running Layer 3 judge (max_concurrent={max_concurrent}, RPM={calls_per_minute})...")
    df = await score_layer3_async(
        df, "response_text",
        max_concurrent=max_concurrent,
        calls_per_minute=calls_per_minute,
        checkpoint_path=target["checkpoint"],
        checkpoint_interval=200,
    )

    # Save scored
    df.to_csv(target["scored_out"], index=False)
    print(f"[{label}] ✅ Saved {len(df):,} rows -> {target['scored_out'].name}")
    print(f"[{label}] Mean empathy: {df['empathy_score'].mean():.2f}")
    return label


async def main():
    # Both files run in parallel. Each gets its own rate limiter.
    # Per-file rate is conservative (300 RPM = 5/sec) so aggregate is 10/sec —
    # safely under OpenRouter Gemini Flash routing capacity.
    tasks = [score_one(t, max_concurrent=15, calls_per_minute=300) for t in TARGETS]
    labels = await asyncio.gather(*tasks)
    print(f"\n🎉 All done: {labels}")


if __name__ == "__main__":
    asyncio.run(main())
