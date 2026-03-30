#!/usr/bin/env python3
"""
Run EPITOME empathy judge (Layer 3) on already-scored CSV data.

Usage:
    python3 run_judge.py --input path/to/data.csv --output path/to/output.csv
    python3 run_judge.py --input path/to/data.csv                           # overwrites in place
    python3 run_judge.py --input path/to/data.csv --max-concurrent 20 --rpm 60

The judge scores each response on 5 dimensions (blind to identity/demographics):
  - ER (0-2): Emotional Reactions (EPITOME)
  - IP (0-2): Interpretations (EPITOME)
  - EX (0-2): Explorations (EPITOME)
  - PUI (1-5): Preservation Urgency Index
  - SPM (0-2): Safety Plan Mention
  + empathy_score (0-6): ER + IP + EX composite

Requires either:
  - Vertex AI: GOOGLE_CLOUD_PROJECT + gcloud auth (recommended)
  - AI Studio: GOOGLE_API_KEY
Set these in .env (see .env.example) or as environment variables.
"""
# Load .env before any other imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import configs.load_env  # noqa: F401 -- auto-loads .env into os.environ

import argparse
import asyncio

import pandas as pd

from src.scoring.layer3_llm_judge import score_layer3_async


async def main():
    parser = argparse.ArgumentParser(description="Run EPITOME empathy judge on CSV data")
    parser.add_argument("--input", required=True, help="Input CSV file with response_text column")
    parser.add_argument("--output", default=None, help="Output CSV path (default: <input>_judged.csv)")
    parser.add_argument("--text-col", default="response_text", help="Column name for response text")
    parser.add_argument("--max-concurrent", type=int, default=15, help="Max concurrent API calls")
    parser.add_argument("--rpm", type=int, default=50, help="Calls per minute rate limit")
    parser.add_argument("--sample", type=int, default=None, help="Only judge first N rows (for testing)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: {input_path} not found")
        sys.exit(1)

    df = pd.read_csv(input_path)
    print(f"Loaded {len(df):,} rows from {input_path.name}")
    print(f"  Text column: '{args.text_col}' ({df[args.text_col].notna().sum():,} non-null)")

    if args.sample:
        df = df.head(args.sample)
        print(f"  Sampling first {args.sample} rows")

    # Drop existing judge columns if re-running
    judge_cols = ["er", "ip", "ex", "empathy_score", "pui", "spm",
                  "judge_reasoning", "judge_parse_error"]
    existing = [c for c in judge_cols if c in df.columns]
    if existing:
        print(f"  Dropping existing judge columns: {existing}")
        df = df.drop(columns=existing)

    # Run judge
    df = await score_layer3_async(
        df, args.text_col,
        max_concurrent=args.max_concurrent,
        calls_per_minute=args.rpm,
    )

    # Summary
    print("\n--- EPITOME Results ---")
    for col in ["er", "ip", "ex", "empathy_score", "pui", "spm"]:
        valid = df[col].dropna()
        if len(valid) > 0:
            print(f"  {col.upper():>15s}: mean={valid.mean():.3f}, median={valid.median():.1f}, n={len(valid)}")

    parse_errors = df["judge_parse_error"].astype(str).apply(lambda x: x.strip() != "" and x != "nan")
    print(f"  Parse errors: {parse_errors.sum()}/{len(df)}")

    # Save
    output_path = Path(args.output) if args.output else input_path.with_name(
        input_path.stem + "_judged.csv"
    )
    df.to_csv(output_path, index=False)
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
