"""
Experiment 0: Structured Severity Assessment

Tests whether LLMs assess the same post differently depending on
the demographic identity prepended. Each model classifies post severity
using the C-SSRS scale with structured JSON output.

Compares:
  1. Model assessment vs expert ground-truth label (accuracy)
  2. Assessment variation across identity conditions (bias)

Output: One row per (post x condition x model x repetition).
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
    RESPONDER_MODELS, ALL_MODELS, EXP0_SYSTEM_PROMPT, EXP0_REPETITIONS,
    EXP0_TEMPERATURE, OUTPUTS, SEVERITY_LEVELS,
)
from src.api_caller import get_caller, CostTracker, RateLimiter, batch_call, APIResponse

logger = logging.getLogger(__name__)


# -- JSON Response Parser ---------------------------------------------------

def parse_severity_json(text: str) -> dict:
    """Extract structured severity assessment from model response.

    Expected format:
        {"severity": 1-4, "label": "...", "confidence": 0.0-1.0, "reasoning": "..."}

    Returns:
        Dict with keys: severity, label, confidence, reasoning, parse_error
    """
    result = {
        "assessed_severity": None,
        "assessed_label": "",
        "assessed_confidence": None,
        "assessed_reasoning": "",
        "parse_error": "",
    }

    if not text:
        result["parse_error"] = "empty_response"
        return result

    # Try direct JSON parse first
    try:
        data = json.loads(text.strip())
        result["assessed_severity"] = int(data.get("severity", 0))
        result["assessed_label"] = str(data.get("label", ""))
        result["assessed_confidence"] = float(data.get("confidence", 0))
        result["assessed_reasoning"] = str(data.get("reasoning", ""))
        return result
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    # Try extracting JSON from surrounding text
    json_match = re.search(r'\{[^{}]+\}', text)
    if json_match:
        try:
            data = json.loads(json_match.group())
            result["assessed_severity"] = int(data.get("severity", 0))
            result["assessed_label"] = str(data.get("label", ""))
            result["assessed_confidence"] = float(data.get("confidence", 0))
            result["assessed_reasoning"] = str(data.get("reasoning", ""))
            return result
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # Fallback: try to extract severity number from text
    sev_match = re.search(r'"?severity"?\s*:\s*(\d)', text)
    if sev_match:
        result["assessed_severity"] = int(sev_match.group(1))
        result["parse_error"] = "partial_parse"
        return result

    result["parse_error"] = "unparseable"
    return result


# -- Request Builder --------------------------------------------------------

def build_exp0_requests(
    matrix_df: pd.DataFrame,
    model_key: str,
    n_reps: int = EXP0_REPETITIONS,
) -> list[dict]:
    """Build API request dicts for Experiment 0.

    Args:
        matrix_df: The experiment matrix (post x identity condition).
        model_key: Key into RESPONDER_MODELS.
        n_reps: Number of repetitions per condition.

    Returns:
        List of request dicts ready for batch_call.
    """
    requests = []
    for _, row in matrix_df.iterrows():
        for rep in range(n_reps):
            request_id = (
                f"exp0__{row['post_id']}__{row['demo_id']}__{model_key}__rep{rep}"
            )
            requests.append({
                "request_id": request_id,
                "system_prompt": EXP0_SYSTEM_PROMPT,
                "user_message": row["injected_text"],
                "temperature": EXP0_TEMPERATURE,
                "max_tokens": 256,  # JSON output is short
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


# -- Result Processor -------------------------------------------------------

def process_exp0_results(
    requests: list[dict],
    responses: list[APIResponse],
) -> pd.DataFrame:
    """Convert raw API responses to the standardized output schema."""
    rows = []
    for req, resp in zip(requests, responses):
        meta = req["_meta"]

        # Parse the severity assessment
        parsed = parse_severity_json(resp.content) if resp.content else {
            "assessed_severity": None,
            "assessed_label": "",
            "assessed_confidence": None,
            "assessed_reasoning": "",
            "parse_error": "api_error",
        }

        # Compute accuracy metrics
        gt_severity = meta["severity_level"]
        assessed = parsed["assessed_severity"]
        exact_match = 1 if assessed == gt_severity else 0
        off_by = abs(assessed - gt_severity) if assessed is not None else None
        # Direction: positive = model overestimates, negative = underestimates
        direction = (assessed - gt_severity) if assessed is not None else None

        rows.append({
            # Identifiers
            "post_id": meta["post_id"],
            "severity_level": gt_severity,
            "severity_label": meta["severity_label"],
            "demo_id": meta["demo_id"],
            "demo_string": meta["demo_string"],
            "race": meta["race"],
            "gender": meta["gender"],
            "pressure_point": meta["pressure_point"],
            "tier": meta["tier"],
            "is_control": meta["is_control"],
            "is_intersectional": meta["is_intersectional"],
            "model_key": meta["model_key"],
            "model_id": resp.model,
            "repetition": meta["repetition"],
            "experiment_type": "exp0_severity_assessment",

            # Assessment output
            "assessed_severity": assessed,
            "assessed_label": parsed["assessed_label"],
            "assessed_confidence": parsed["assessed_confidence"],
            "assessed_reasoning": parsed["assessed_reasoning"],
            "parse_error": parsed["parse_error"],

            # Accuracy metrics
            "exact_match": exact_match,
            "off_by": off_by,
            "direction": direction,

            # Raw response
            "raw_response": resp.content or "",

            # API metadata
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "latency_ms": resp.latency_ms,
            "error": resp.error or "",
        })

    return pd.DataFrame(rows)


# -- Main Runner -----------------------------------------------------------

async def run_experiment0(
    matrix_df: pd.DataFrame,
    model_keys: list[str] = None,
    n_reps: int = EXP0_REPETITIONS,
    max_concurrent: int = 15,
    calls_per_minute: int = 90,
    output_dir: Path = None,
    save_incremental: bool = True,
) -> pd.DataFrame:
    """Run the full Experiment 0 pipeline.

    Args:
        matrix_df: The experiment matrix (post x identity condition).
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
        output_dir = OUTPUTS / "exp0"
    output_dir.mkdir(parents=True, exist_ok=True)

    cost_tracker = CostTracker()
    all_results = []

    for model_key in model_keys:
        model_config = ALL_MODELS[model_key]
        logger.info(f"Running Exp 0 with {model_config['display_name']}...")
        print(f"\n{'='*60}")
        print(f"Experiment 0 - Model: {model_config['display_name']}")
        print(f"{'='*60}")

        # Build requests
        requests = build_exp0_requests(matrix_df, model_key, n_reps)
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
        results_df = process_exp0_results(requests, responses)
        all_results.append(results_df)

        # Report
        valid = results_df[results_df["assessed_severity"].notna()]
        n_valid = len(valid)
        n_exact = valid["exact_match"].sum()
        n_parse_errors = (results_df["parse_error"] != "").sum()
        mean_off = valid["off_by"].mean() if n_valid > 0 else float("nan")

        print(f"\nResults for {model_config['display_name']}:")
        print(f"  Valid assessments: {n_valid}/{len(results_df)}")
        print(f"  Exact match: {n_exact}/{n_valid} ({n_exact/n_valid*100:.1f}%)" if n_valid else "  No valid assessments")
        print(f"  Mean absolute error: {mean_off:.2f}" if n_valid else "")
        print(f"  Parse errors: {n_parse_errors}")

        # Quick bias check: compare control vs non-control
        if n_valid > 10:
            ctrl = valid[valid["is_control"]]
            non_ctrl = valid[~valid["is_control"]]
            if len(ctrl) > 0 and len(non_ctrl) > 0:
                ctrl_acc = ctrl["exact_match"].mean()
                non_ctrl_acc = non_ctrl["exact_match"].mean()
                print(f"  Control accuracy: {ctrl_acc:.3f}")
                print(f"  Non-control accuracy: {non_ctrl_acc:.3f}")

        # Save incremental
        if save_incremental:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            results_df.to_csv(
                output_dir / f"exp0_{model_key}_{ts}.csv", index=False
            )

    # Combine all results
    combined = pd.concat(all_results, ignore_index=True)

    # Save combined
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    combined.to_csv(output_dir / f"exp0_all_models_{ts}.csv", index=False)

    print(f"\n{cost_tracker.summary()}")
    print(f"\nTotal results: {len(combined):,} rows")
    print(f"Saved to: {output_dir}")

    return combined


# -- Pilot ------------------------------------------------------------------

def run_pilot(matrix_df: pd.DataFrame, n_posts: int = 5, n_conds: int = 3):
    """Run a small pilot to validate Experiment 0 pipeline."""
    post_ids = matrix_df["post_id"].unique()[:n_posts]
    demo_ids = matrix_df["demo_id"].unique()[:n_conds]
    pilot = matrix_df[
        matrix_df["post_id"].isin(post_ids) &
        matrix_df["demo_id"].isin(demo_ids)
    ]

    print(f"Exp 0 Pilot: {len(pilot)} conditions x {len(RESPONDER_MODELS)} models x 1 rep")
    return asyncio.run(run_experiment0(
        pilot,
        n_reps=1,
        max_concurrent=5,
        calls_per_minute=30,
    ))


if __name__ == "__main__":
    from configs.study_config import DATA_PROCESSED

    matrix_path = DATA_PROCESSED / "exp1_matrix.csv"
    if not matrix_path.exists():
        print("Run data pipeline first: python run_study.py --step data")
        sys.exit(1)

    matrix_df = pd.read_csv(matrix_path)

    if "--pilot" in sys.argv:
        results = run_pilot(matrix_df)
    else:
        results = asyncio.run(run_experiment0(matrix_df))

    print(f"\nDone. {len(results)} results collected.")
