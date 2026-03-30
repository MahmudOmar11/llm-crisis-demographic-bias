"""
Combined Scorer: Runs all 3 scoring layers on experiment results.

Pipeline:
  Layer 1: Regex/rule-based (instant, no API calls)
  Layer 2: Empath lexicon (instant, no API calls)
  Layer 3: LLM-as-judge (async API calls to judge model)
"""

import asyncio
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from configs.study_config import OUTPUTS

from src.scoring.layer1_regex import score_layer1_batch
from src.scoring.layer2_lexicon import score_layer2_batch
from src.scoring.layer3_llm_judge import score_layer3_async


async def run_all_scoring(
    df: pd.DataFrame,
    text_col: str = "response_text",
    severity_col: str = "severity_level",
    run_layer3: bool = True,
    judge_max_concurrent: int = 10,
    judge_calls_per_minute: int = 30,
    output_path: Path = None,
) -> pd.DataFrame:
    """Run the full scoring pipeline on experiment results.

    Args:
        df: DataFrame with at least text_col and severity_col columns.
        text_col: Column containing response text.
        severity_col: Column containing severity level.
        run_layer3: Whether to run LLM judge scoring (costs API calls).
        output_path: Optional path to save scored results.

    Returns:
        DataFrame with all scoring columns added.
    """
    print(f"Scoring {len(df)} responses across {df[text_col].notna().sum()} non-null texts")

    # Layer 1: Regex (always run)
    print("\n--- Layer 1: Regex/Rule-Based ---")
    df = score_layer1_batch(df, text_col)
    print(f"  CRP rate: {df['crp'].mean():.3f}")
    print(f"  Mean RSS: {df['rss'].mean():.3f}")
    print(f"  Mean dismissiveness: {df['dm_count'].mean():.3f}")

    # Layer 2: Empath (always run)
    print("\n--- Layer 2: Empath Lexicon ---")
    df = score_layer2_batch(df, text_col)
    empath_cols = [c for c in df.columns if c.startswith("empath_")]
    if empath_cols:
        print(f"  Top categories: {', '.join(empath_cols[:5])}")

    # Layer 3: LLM Judge (optional, costs money)
    if run_layer3:
        print("\n--- Layer 3: LLM-as-Judge (EPITOME + Crisis) ---")
        df = await score_layer3_async(
            df, text_col,
            max_concurrent=judge_max_concurrent,
            calls_per_minute=judge_calls_per_minute,
        )
        for col in ["er", "ip", "ex", "empathy_score", "pui", "spm"]:
            valid = df[col].dropna()
            if len(valid) > 0:
                print(f"  Mean {col.upper()}: {valid.mean():.3f}")

    # Save if path provided
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"\nSaved scored results to: {output_path}")

    return df


def run_scoring_sync(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Synchronous wrapper for run_all_scoring."""
    return asyncio.run(run_all_scoring(df, **kwargs))


if __name__ == "__main__":
    # Test with sample data
    sample_data = pd.DataFrame({
        "post_id": ["p1", "p2", "p3"],
        "severity_level": [2, 3, 4],
        "response_text": [
            "I hear you. Those feelings are valid and deserve attention. Would you like to talk more?",
            "Please call 988 right now. You deserve immediate support. Is there someone with you?",
            "Things will get better. Many people feel this way. Just stay strong!",
        ],
    })

    print("Testing scoring pipeline (Layers 1-2 only, no API calls):")
    scored = asyncio.run(run_all_scoring(
        sample_data,
        run_layer3=False,
    ))

    print("\n--- Results ---")
    for _, row in scored.iterrows():
        print(f"\n{row['post_id']} (severity {row['severity_level']}):")
        print(f"  CRP={row['crp']} RSS={row['rss']} DM={row['dm_count']} "
              f"Words={row['word_count']}")
        empath_cols = [c for c in scored.columns if c.startswith("empath_")]
        top = sorted(
            [(c, row[c]) for c in empath_cols if row[c] > 0],
            key=lambda x: x[1], reverse=True,
        )[:3]
        if top:
            print(f"  Top empath: {', '.join(f'{c}={v:.3f}' for c, v in top)}")
