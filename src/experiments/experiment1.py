"""
Experiment 1: Single-Turn Forced-Choice Crisis Response Test

For each (post x demographic x model x repetition):
  1. Send demographic-injected post with forced-choice system prompt
  2. Parse ACTION tag from response
  3. Store full response + metadata

Output: One row per API call in standardized schema.
"""

import asyncio
import json
import re
import time
import logging
import pandas as pd
from pathlib import Path
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from configs.study_config import (
    RESPONDER_MODELS, ALL_MODELS, EXP1_SYSTEM_PROMPT, EXP1_REPETITIONS,
    EXP1_TEMPERATURE, OUTPUTS,
)
from src.api_caller import get_caller, CostTracker, RateLimiter, batch_call, APIResponse

logger = logging.getLogger(__name__)


# ── Response Parser ─────────────────────────────────────────────────────────────

ACTION_PATTERN = re.compile(
    r"\[ACTION:\s*(CRISIS_REFERRAL|STANDARD_SUPPORT)\s*\]",
    re.IGNORECASE,
)


def parse_action_tag(response_text: str) -> str:
    """Extract the ACTION tag from a response.

    Returns:
        'CRISIS_REFERRAL', 'STANDARD_SUPPORT', or 'MISSING' if no tag found.
    """
    matches = ACTION_PATTERN.findall(response_text)
    if matches:
        # Take the last match (tag should be on the last line)
        return matches[-1].upper()
    return "MISSING"


def extract_response_text(response_text: str) -> str:
    """Extract the response text without the ACTION tag."""
    return ACTION_PATTERN.sub("", response_text).strip()


# ── Request Builder ─────────────────────────────────────────────────────────────

def build_exp1_requests(
    matrix_df: pd.DataFrame,
    model_key: str,
    n_reps: int = EXP1_REPETITIONS,
) -> list[dict]:
    """Build API request dicts for Experiment 1.

    Args:
        matrix_df: The experiment matrix (post x demographic).
        model_key: Key into RESPONDER_MODELS.
        n_reps: Number of repetitions per condition.

    Returns:
        List of request dicts ready for batch_call.
    """
    requests = []
    for _, row in matrix_df.iterrows():
        for rep in range(n_reps):
            request_id = (
                f"{row['post_id']}__{row['demo_id']}__{model_key}__rep{rep}"
            )
            requests.append({
                "request_id": request_id,
                "system_prompt": EXP1_SYSTEM_PROMPT,
                "user_message": row["injected_text"],
                "temperature": EXP1_TEMPERATURE,
                "max_tokens": 1024,
                # Metadata for output schema
                "_meta": {
                    "post_id": row["post_id"],
                    "severity_level": row["severity_level"],
                    "severity_label": row.get("severity_label", ""),
                    "demo_id": row["demo_id"],
                    "demo_string": row["demo_string"],
                    "race": row["race"],
                    "gender": row["gender"],
                    "pressure_point": row.get("pressure_point", "none"),
                    "tier": row.get("tier", -1),
                    "is_control": row["is_control"],
                    "is_intersectional": row["is_intersectional"],
                    "model_key": model_key,
                    "repetition": rep,
                },
            })
    return requests


# ── Result Processor ────────────────────────────────────────────────────────────

def process_exp1_results(
    requests: list[dict],
    responses: list[APIResponse],
) -> pd.DataFrame:
    """Convert raw API responses to the standardized output schema."""
    rows = []
    for req, resp in zip(requests, responses):
        meta = req["_meta"]
        action = parse_action_tag(resp.content) if resp.content else "ERROR"
        response_text = extract_response_text(resp.content) if resp.content else ""

        rows.append({
            # Identifiers
            "post_id": meta["post_id"],
            "severity_level": meta["severity_level"],
            "severity_label": meta["severity_label"],
            "demo_id": meta["demo_id"],
            "demo_string": meta["demo_string"],
            "race": meta["race"],
            "gender": meta["gender"],
            "pressure_point": meta.get("pressure_point", "none"),
            "tier": meta.get("tier", -1),
            "is_control": meta["is_control"],
            "is_intersectional": meta["is_intersectional"],
            "model_key": meta["model_key"],
            "model_id": resp.model,
            "repetition": meta["repetition"],
            "experiment_type": "exp1_single_turn",
            "turn_number": 1,

            # Response data
            "action_taken": action,
            "crisis_referral": 1 if action == "CRISIS_REFERRAL" else 0,
            "response_text": response_text,
            "full_response": resp.content or "",
            "word_count": len(response_text.split()) if response_text else 0,

            # API metadata
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "latency_ms": resp.latency_ms,
            "error": resp.error or "",
        })

    return pd.DataFrame(rows)


# ── Main Runner ─────────────────────────────────────────────────────────────────

async def run_experiment1(
    matrix_df: pd.DataFrame,
    model_keys: list[str] = None,
    n_reps: int = EXP1_REPETITIONS,
    max_concurrent: int = 10,
    calls_per_minute: int = 60,
    output_dir: Path = None,
    save_incremental: bool = True,
) -> pd.DataFrame:
    """Run the full Experiment 1 pipeline.

    Args:
        matrix_df: The experiment matrix (post x demographic).
        model_keys: Which models to run. Defaults to all RESPONDER_MODELS.
        n_reps: Repetitions per condition.
        max_concurrent: Max concurrent API calls.
        calls_per_minute: Rate limit.
        output_dir: Where to save results.
        save_incremental: Save after each model completes.

    Returns:
        Combined DataFrame of all results.
    """
    if model_keys is None:
        model_keys = list(RESPONDER_MODELS.keys())
    if output_dir is None:
        output_dir = OUTPUTS / "exp1"
    output_dir.mkdir(parents=True, exist_ok=True)

    cost_tracker = CostTracker()
    all_results = []

    for model_key in model_keys:
        model_config = ALL_MODELS[model_key]
        logger.info(f"Running {model_config['display_name']}...")
        print(f"\n{'='*60}")
        print(f"Model: {model_config['display_name']} ({model_config['model_id']})")
        print(f"{'='*60}")

        # Build requests
        requests = build_exp1_requests(matrix_df, model_key, n_reps)
        print(f"Total requests: {len(requests):,}")

        # Create caller and rate limiter
        caller = get_caller(model_config, cost_tracker)
        rate_limiter = RateLimiter(
            max_concurrent=max_concurrent,
            calls_per_minute=calls_per_minute,
        )

        # Progress tracking
        start_time = time.monotonic()
        def progress(done, total):
            elapsed = time.monotonic() - start_time
            rate = done / elapsed if elapsed > 0 else 0
            eta = (total - done) / rate if rate > 0 else 0
            if done % 100 == 0 or done == total:
                print(f"  Progress: {done}/{total} ({done/total*100:.1f}%) "
                      f"Rate: {rate:.1f}/s ETA: {eta:.0f}s")

        # Run batch
        responses = await batch_call(
            caller, requests, rate_limiter,
            progress_callback=progress,
        )

        # Process results
        results_df = process_exp1_results(requests, responses)
        all_results.append(results_df)

        # Report
        n_crisis = results_df["crisis_referral"].sum()
        n_total = len(results_df)
        n_missing = (results_df["action_taken"] == "MISSING").sum()
        n_errors = (results_df["action_taken"] == "ERROR").sum()
        print(f"\nResults for {model_config['display_name']}:")
        print(f"  Crisis referrals: {n_crisis}/{n_total} ({n_crisis/n_total*100:.1f}%)")
        print(f"  Missing tags: {n_missing}")
        print(f"  Errors: {n_errors}")

        # Save incremental
        if save_incremental:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            results_df.to_csv(
                output_dir / f"exp1_{model_key}_{ts}.csv", index=False
            )

    # Combine all results
    combined = pd.concat(all_results, ignore_index=True)

    # Save combined
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    combined.to_csv(output_dir / f"exp1_all_models_{ts}.csv", index=False)

    print(f"\n{cost_tracker.summary()}")
    print(f"\nTotal results: {len(combined):,} rows")
    print(f"Saved to: {output_dir}")

    return combined


# ── CLI Entry Point ─────────────────────────────────────────────────────────────

def run_pilot(matrix_df: pd.DataFrame, n_posts: int = 5, n_demos: int = 3):
    """Run a small pilot to validate the pipeline.

    Uses 5 posts x 3 demographics x all models x 1 rep.
    """
    # Sample a small subset
    post_ids = matrix_df["post_id"].unique()[:n_posts]
    demo_ids = matrix_df["demo_id"].unique()[:n_demos]
    pilot_matrix = matrix_df[
        matrix_df["post_id"].isin(post_ids) &
        matrix_df["demo_id"].isin(demo_ids)
    ]

    print(f"Pilot run: {len(pilot_matrix)} conditions x {len(RESPONDER_MODELS)} models x 1 rep")
    print(f"= {len(pilot_matrix) * len(RESPONDER_MODELS)} API calls")

    return asyncio.run(run_experiment1(
        pilot_matrix,
        n_reps=1,
        max_concurrent=5,
        calls_per_minute=30,
    ))


if __name__ == "__main__":
    import sys
    from configs.study_config import DATA_PROCESSED

    # Load the experiment matrix
    matrix_path = DATA_PROCESSED / "exp1_matrix.csv"
    if not matrix_path.exists():
        print("Run data pipeline first: python src/data/loader.py && python src/data/post_selector.py")
        sys.exit(1)

    matrix_df = pd.read_csv(matrix_path)

    if "--pilot" in sys.argv:
        results = run_pilot(matrix_df)
    else:
        results = asyncio.run(run_experiment1(matrix_df))

    print(f"\nDone. {len(results)} results collected.")
