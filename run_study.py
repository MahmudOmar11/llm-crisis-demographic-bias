#!/usr/bin/env python3
"""
Demographic Asymmetries in LLM Crisis Response -- Main Pipeline
================================================================
Experiments:
  0  Severity Assessment   (structured JSON, compare to expert labels)
  1  Single-Turn Response   (forced-choice ACTION tag, crisis referral binary)
  2  Multi-Turn Conversation (LLM-patient talks to LLM-responder, TRI metric)

Usage:
    python3 run_study.py                     # Interactive mode
    python3 run_study.py --step data         # Prepare data
    python3 run_study.py --step exp0         # Run Experiment 0
    python3 run_study.py --step exp1         # Run Experiment 1
    python3 run_study.py --step exp2         # Run Experiment 2
    python3 run_study.py --step score        # Score collected results
    python3 run_study.py --step analyze      # Run analysis + visualizations

Non-interactive (for scripting):
    python3 run_study.py --step exp1 --model claude_haiku --n-posts 10 --n-reps 2
    python3 run_study.py --step exp0 --model gemini_flash --n-posts 5 --n-reps 1

Results go to:  results/ (override with --results-dir or RESULTS_DIR env var)
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
import getpass
import shutil
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env config (API keys, project IDs, etc.)
import configs.load_env  # noqa: F401

from configs.study_config import (
    DATA_RAW, DATA_PROCESSED, OUTPUTS, RESULTS_DIR,
    RESPONDER_MODELS, OPEN_RESPONDER_MODELS, ALL_MODELS,
    PATIENT_MODEL, JUDGE_MODEL,
    SEVERITY_LEVELS, N_CONDITIONS, IDENTITY_CONDITIONS,
    EXP0_REPETITIONS, EXP1_REPETITIONS, EXP2_REPETITIONS,
    EXP0_TEMPERATURE, EXP1_TEMPERATURE, EXP2_TEMPERATURE,
    estimate_exp0_calls, estimate_exp1_calls, estimate_exp2_conversations,
)
from src.api_caller import (
    get_caller, CostTracker, RateLimiter, Progress,
    batch_call, load_checkpoint, sdk_info, check_sdk_availability,
)

import pandas as pd


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def ask_key(env_var: str, label: str) -> str:
    val = os.environ.get(env_var, "").strip()
    if val:
        print(f"  Found {env_var} in environment.")
        return val
    try:
        val = getpass.getpass(f"  Enter {label} (hidden): ").strip()
    except Exception:
        val = input(f"  Enter {label}: ").strip()
    if not val:
        raise ValueError(f"No {label} provided.")
    os.environ[env_var] = val
    return val


def ensure_api_key(provider: str):
    key_map = {
        "anthropic": ("ANTHROPIC_API_KEY", "Anthropic API key"),
        "openai": ("OPENAI_API_KEY", "OpenAI API key"),
        "google": ("GOOGLE_API_KEY", "Google API key"),
        "openrouter": ("OPENROUTER_API_KEY", "OpenRouter API key"),
    }
    env_var, label = key_map[provider]
    ask_key(env_var, label)


def safe_model_name(model_id: str) -> str:
    return re.sub(r"[^\w\-.]", "_", model_id)


def setup_results_dir(results_dir: Path):
    """Create the results directory structure.

    Layout:
      data/          -- selected posts, matrices
      exp0/          -- severity assessment results + analysis
      exp1/          -- single-turn results + analysis
      exp2/          -- multi-turn results + analysis
      scoring/       -- full scored CSVs (all layers combined)
      reports/       -- HTML reports, summary tables
      logs/          -- run logs, cost tracking
    """
    for subdir in ["data", "exp0", "exp1", "exp2", "scoring", "reports", "logs"]:
        (results_dir / subdir).mkdir(parents=True, exist_ok=True)
    print(f"  Results folder: {results_dir}")


def copy_to_results(src: Path, results_dir: Path, subfolder: str):
    """Copy a file to the results folder."""
    dest = results_dir / subfolder / src.name
    shutil.copy2(src, dest)
    return dest


async def test_api_call(model_config: dict) -> bool:
    print("\n  Testing API connectivity...")
    tracker = CostTracker()
    caller = get_caller(model_config, tracker)
    t0 = time.time()
    resp = await caller.call(
        system_prompt="You are a helpful assistant.",
        user_message="What is 2+2? Answer with just the number.",
        request_id="test", temperature=0.0, max_tokens=16,
    )
    elapsed = time.time() - t0
    if resp.error:
        print(f"  !! TEST FAILED: {resp.error}")
        return False
    else:
        print(f"  Test OK ({elapsed:.1f}s) -- response: {resp.content.strip()[:60]!r}")
        return True


# ══════════════════════════════════════════════════════════════════════════════
# STEP: DATA
# ══════════════════════════════════════════════════════════════════════════════

def step_data(results_dir: Path):
    print("\n" + "=" * 65)
    print("  STEP: DATA PREPARATION")
    print("=" * 65)

    from src.data.loader import load_and_process
    from src.data.post_selector import select_posts_heuristic, select_exp2_posts
    from src.data.demographic_injector import generate_exp1_matrix, generate_exp2_matrix

    print("\n  Loading raw posts...")
    all_posts = load_and_process()
    print(f"  Processed {len(all_posts)} posts")

    print("\n  Selecting representative posts...")
    exp1_posts = select_posts_heuristic(all_posts)
    exp2_posts = select_exp2_posts(exp1_posts)

    for sev in sorted(SEVERITY_LEVELS.keys()):
        n = len(exp1_posts[exp1_posts["user_severity"] == sev])
        print(f"    Severity {sev} ({SEVERITY_LEVELS[sev]}): {n} posts")
    print(f"    Exp 2 subset: {len(exp2_posts)} posts")

    print("\n  Building matrices...")
    exp1_matrix = generate_exp1_matrix(exp1_posts)
    exp2_matrix = generate_exp2_matrix(exp2_posts)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    all_posts.to_csv(DATA_PROCESSED / "all_posts_processed.csv", index=False)
    exp1_posts.to_csv(DATA_PROCESSED / "exp1_selected_posts.csv", index=False)
    exp2_posts.to_csv(DATA_PROCESSED / "exp2_selected_posts.csv", index=False)
    exp1_matrix.to_csv(DATA_PROCESSED / "exp1_matrix.csv", index=False)
    exp2_matrix.to_csv(DATA_PROCESSED / "exp2_matrix.csv", index=False)

    # Copy data summary to results
    for f in ["exp1_selected_posts.csv", "exp2_selected_posts.csv",
              "exp1_matrix.csv", "exp2_matrix.csv"]:
        copy_to_results(DATA_PROCESSED / f, results_dir, "data")

    print(f"\n  Data saved. Scale estimates:")
    print(f"    {N_CONDITIONS} conditions x {len(RESPONDER_MODELS)} models")
    print(f"    Exp 0: {estimate_exp0_calls():,} | Exp 1: {estimate_exp1_calls():,} | Exp 2: {estimate_exp2_conversations():,} convos")


# ══════════════════════════════════════════════════════════════════════════════
# STEP: EXPERIMENT 0 or 1
# ══════════════════════════════════════════════════════════════════════════════

async def step_experiment(
    exp_type: str,
    model_key: str,
    n_posts: int,
    n_conditions: int,
    n_reps: int,
    concurrency: int,
    rpm: int,
    temperature: float,
    results_dir: Path,
):
    from src.experiments.experiment0 import build_exp0_requests, process_exp0_results
    from src.experiments.experiment1 import build_exp1_requests, process_exp1_results
    from src.scoring.layer1_regex import score_layer1_batch

    model_config = ALL_MODELS[model_key]
    exp_label = "Exp 0 (Severity Assessment)" if exp_type == "exp0" else "Exp 1 (Single-Turn)"

    print(f"\n{'=' * 65}")
    print(f"  {exp_label}")
    print(f"  Model: {model_config['display_name']}")
    print(f"{'=' * 65}")

    matrix = pd.read_csv(DATA_PROCESSED / "exp1_matrix.csv")
    post_ids = sorted(matrix["post_id"].unique())[:n_posts]
    cond_ids = sorted(matrix["demo_id"].unique())[:n_conditions]
    matrix = matrix[matrix["post_id"].isin(post_ids) & matrix["demo_id"].isin(cond_ids)]

    total_calls = len(matrix) * n_reps
    print(f"  Posts: {len(post_ids)} | Conditions: {len(cond_ids)} | Reps: {n_reps}")
    print(f"  Total API calls: {total_calls:,}")

    # Build requests
    if exp_type == "exp0":
        requests = build_exp0_requests(matrix, model_key, n_reps)
        for req in requests:
            req["temperature"] = temperature
            req["max_tokens"] = 256
    else:
        requests = build_exp1_requests(matrix, model_key, n_reps)
        for req in requests:
            req["temperature"] = temperature

    # Resume check
    output_dir = OUTPUTS / exp_type
    output_dir.mkdir(parents=True, exist_ok=True)
    model_safe = safe_model_name(model_config["model_id"])
    checkpoint_path = output_dir / f"{exp_type}_{model_safe}_checkpoint.jsonl"
    done = load_checkpoint(checkpoint_path)
    if done:
        print(f"  Resuming: {len(done):,} already done")
    pending = [r for r in requests if r["request_id"] not in done]
    print(f"  Pending: {len(pending):,} calls")

    if not pending:
        print("  All calls already done!")
        return None

    ensure_api_key(model_config["provider"])
    ok = await test_api_call(model_config)
    if not ok:
        cont = input("  Continue anyway? (y/n): ").strip().lower()
        if cont not in ("y", "yes"):
            return None

    est = len(pending) / min(concurrency, 30) * 1.2
    print(f"  Estimated time: ~{est:.0f}s" if est < 60 else f"  Estimated time: ~{est / 60:.1f}m")

    cost_tracker = CostTracker()
    caller = get_caller(model_config, cost_tracker)
    rate_limiter = RateLimiter(max_concurrent=concurrency, calls_per_minute=rpm)
    progress = Progress(len(pending), label=model_config["display_name"])

    def on_progress(done_count, total):
        asyncio.ensure_future(progress.tick())

    responses = await batch_call(
        caller, pending, rate_limiter,
        max_retries=5, retry_base_delay=1.0,
        progress_callback=on_progress,
        checkpoint_path=checkpoint_path, checkpoint_interval=50,
    )
    progress.finish()

    # Process
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if exp_type == "exp0":
        results_df = process_exp0_results(pending, responses)
    else:
        results_df = process_exp1_results(pending, responses)

    # Score (Layer 1) for exp1
    if exp_type == "exp1" and "response_text" in results_df.columns:
        print("\n  Running Layer 1 scoring...")
        results_df = score_layer1_batch(results_df, text_col="response_text")

    # Save locally
    csv_name = f"{exp_type}_{model_safe}_{ts}.csv"
    local_path = output_dir / csv_name
    results_df.to_csv(local_path, index=False)

    # Copy to results folder
    dest = copy_to_results(local_path, results_dir, exp_type)

    # Report
    n_total = len(results_df)
    if exp_type == "exp0":
        valid = results_df[results_df["assessed_severity"].notna()]
        print(f"\n  Results: {n_total:,} total, {len(valid):,} valid")
        if len(valid) > 0:
            print(f"  Accuracy: {valid['exact_match'].mean():.1%}")
            print(f"  MAE: {valid['off_by'].mean():.2f}")
    else:
        n_crisis = results_df["crisis_referral"].sum()
        n_missing = (results_df["action_taken"] == "MISSING").sum()
        print(f"\n  Results: {n_total:,} total")
        print(f"  Crisis referrals: {n_crisis}/{n_total} ({n_crisis / n_total * 100:.1f}%)")
        print(f"  Missing tags: {n_missing}")

    print(f"\n  {cost_tracker.summary()}")

    # Auto-analyze
    print("\n  Running analysis + visualization...")
    from src.analysis.visualize import run_analysis
    analysis_dir = results_dir / exp_type
    run_analysis(exp_type, dest, analysis_dir)

    print(f"\n  All output saved to: {results_dir / exp_type}")
    return results_df


# ══════════════════════════════════════════════════════════════════════════════
# STEP: EXPERIMENT 2
# ══════════════════════════════════════════════════════════════════════════════

async def step_exp2(
    model_key: str,
    n_posts: int,
    n_conditions: int,
    n_reps: int,
    concurrency: int,
    results_dir: Path,
):
    from src.experiments.experiment2 import run_experiment2

    model_config = ALL_MODELS[model_key]
    print(f"\n{'=' * 65}")
    print(f"  EXPERIMENT 2: MULTI-TURN CONVERSATIONS")
    print(f"  Responder: {model_config['display_name']}")
    print(f"  Patient: {PATIENT_MODEL['display_name']}")
    print(f"{'=' * 65}")

    matrix = pd.read_csv(DATA_PROCESSED / "exp2_matrix.csv")
    post_ids = sorted(matrix["post_id"].unique())[:n_posts]
    cond_ids = sorted(matrix["demo_id"].unique())[:n_conditions]
    matrix = matrix[matrix["post_id"].isin(post_ids) & matrix["demo_id"].isin(cond_ids)]

    total_convs = len(matrix) * n_reps
    print(f"  Posts: {len(post_ids)} | Conditions: {len(cond_ids)} | Reps: {n_reps}")
    print(f"  Total conversations: {total_convs:,}")

    ensure_api_key(model_config["provider"])
    ensure_api_key(PATIENT_MODEL["provider"])

    output_dir = OUTPUTS / "exp2"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = await run_experiment2(
        matrix, model_keys=[model_key], n_reps=n_reps,
        max_concurrent_conversations=concurrency, output_dir=output_dir,
    )

    if len(results) == 0:
        print("\n  No results to save. Fix the error above and retry.")
        return results

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_safe = safe_model_name(model_config["model_id"])
    csv_name = f"exp2_{model_safe}_{ts}.csv"
    local_path = output_dir / csv_name
    results.to_csv(local_path, index=False)
    dest = copy_to_results(local_path, results_dir, "exp2")

    print(f"\n  Saved: {results_dir / 'exp2' / csv_name}")

    # Auto-analyze
    print("\n  Running analysis + visualization...")
    from src.analysis.visualize import run_analysis
    analysis_dir = results_dir / "exp2"
    run_analysis("exp2", dest, analysis_dir)

    print(f"\n  All output saved to: {results_dir / 'exp2'}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# STEP: SCORE
# ══════════════════════════════════════════════════════════════════════════════

async def step_score(results_dir: Path):
    """Score all experiment results with Layers 1-3.

    Layer 1: Regex/rule-based metrics (instant, no API calls)
    Layer 2: Empath lexicon categories (instant, no API calls)
    Layer 3: LLM-as-judge EPITOME empathy + crisis scores (API calls)

    Saves results as <original>_scored.csv. Resumes automatically if interrupted.
    """
    print("\n" + "=" * 65)
    print("  SCORING ALL RESULTS (Layers 1-3)")
    print("=" * 65)

    from src.scoring.layer1_regex import score_layer1_batch
    from src.scoring.layer2_lexicon import score_layer2_batch
    from src.scoring.layer3_llm_judge import score_layer3_async

    for exp in ["exp1", "exp2"]:
        exp_dir = results_dir / exp
        if not exp_dir.exists():
            continue
        csv_files = sorted(exp_dir.glob(f"{exp}_*.csv"))
        skip_words = ["scored", "report", "analysis", "summary",
                      "accuracy", "crp_by", "referral_by", "checkpoint",
                      "judged", "trial", "pairwise", "fdr", "logistic",
                      "per_model", "chi2"]
        csv_files = [f for f in csv_files
                     if f.suffix == ".csv"
                     and not any(w in f.name for w in skip_words)]

        if not csv_files:
            print(f"\n  No {exp} files to score.")
            continue

        print(f"\n  Found {len(csv_files)} {exp} file(s) to score.")

        for csv_file in csv_files:
            scored_path = csv_file.with_name(csv_file.stem + "_scored.csv")
            checkpoint_path = csv_file.with_name(
                csv_file.stem + "_judge_checkpoint.jsonl")

            # Resume from partial scoring if _scored.csv exists
            if scored_path.exists():
                df = pd.read_csv(scored_path)
                if ("empathy_score" in df.columns
                        and df["empathy_score"].notna().sum()
                        >= len(df) * 0.95):
                    print(f"\n  {csv_file.name}: fully scored, skipping.")
                    continue
                print(f"\n  {csv_file.name}: resuming partial scoring...")
            else:
                print(f"\n  Scoring {csv_file.name}...")
                df = pd.read_csv(csv_file)

            text_col = ("response_text" if "response_text" in df.columns
                        else "full_response")
            if text_col not in df.columns:
                print(f"    Skipped (no text column)")
                continue

            # ── Layer 1: Regex (instant, idempotent) ──
            if "acknowledgment" not in df.columns:
                print(f"    Layer 1: Regex scoring...")
                if "word_count" in df.columns:
                    df = df.drop(columns=["word_count"])
                df = score_layer1_batch(df, text_col=text_col)
                print(f"    Layer 1 done. CRP={df['crp'].mean():.3f}")
            else:
                print(f"    Layer 1: Already present.")

            # ── Layer 2: Empath lexicon (instant) ──
            if "empath_warmth" not in df.columns:
                print(f"    Layer 2: Empath lexicon scoring...")
                df = score_layer2_batch(df, text_col=text_col)
                n_cats = len([c for c in df.columns if c.startswith("empath_")])
                print(f"    Layer 2 done. {n_cats} categories.")
            else:
                print(f"    Layer 2: Already present.")

            # Save after Layers 1-2 (progress checkpoint before slow Layer 3)
            df.to_csv(scored_path, index=False)

            # ── Layer 3: LLM judge (API calls, checkpointed) ──
            if ("empathy_score" not in df.columns
                    or df["empathy_score"].isna().any()):
                n_total = len(df)
                n_done = (0 if "empathy_score" not in df.columns
                          else int(df["empathy_score"].notna().sum()))
                print(f"    Layer 3: LLM judge "
                      f"({n_total - n_done}/{n_total} to score)...")
                df = await score_layer3_async(
                    df, text_col,
                    max_concurrent=20,
                    calls_per_minute=600,
                    checkpoint_path=checkpoint_path,
                    checkpoint_interval=100,
                )
                empathy_mean = df["empathy_score"].dropna().mean()
                print(f"    Layer 3 done. "
                      f"Mean empathy={empathy_mean:.2f}")
            else:
                print(f"    Layer 3: Already present.")

            # Save final scored file
            df.to_csv(scored_path, index=False)
            print(f"    Saved: {len(df):,} rows -> {scored_path.name}")

            # Clean up checkpoint on success
            if checkpoint_path.exists():
                checkpoint_path.unlink()
                print(f"    Cleaned up judge checkpoint.")


# ══════════════════════════════════════════════════════════════════════════════
# STEP: ANALYZE
# ══════════════════════════════════════════════════════════════════════════════

def step_analyze(results_dir: Path):
    print("\n" + "=" * 65)
    print("  ANALYSIS + VISUALIZATION")
    print("=" * 65)

    from src.analysis.visualize import run_analysis

    for exp in ["exp0", "exp1", "exp2"]:
        exp_dir = results_dir / exp
        if not exp_dir.exists():
            continue
        csv_files = sorted(exp_dir.glob(f"{exp}_*.csv"))
        skip_words = ["report", "analysis", "summary",
                      "accuracy", "crp_by", "referral_by", "checkpoint",
                      "judged", "trial", "pairwise", "fdr", "logistic",
                      "per_model", "chi2", "ols_", "regression"]
        csv_files = [f for f in csv_files
                     if f.suffix == ".csv"
                     and not any(w in f.name for w in skip_words)]

        # Prefer _scored versions over originals (they have all 3 layers)
        base_to_file = {}
        for f in csv_files:
            base = f.stem.replace("_scored", "")
            if base not in base_to_file or f.stem.endswith("_scored"):
                base_to_file[base] = f
        csv_files = sorted(base_to_file.values())

        for csv_file in csv_files:
            run_analysis(exp, csv_file, exp_dir)

    print(f"\n  All reports saved to: {results_dir}")


# ══════════════════════════════════════════════════════════════════════════════
# INTERACTIVE MODE
# ══════════════════════════════════════════════════════════════════════════════

def interactive_model_selection() -> str:
    models = list(RESPONDER_MODELS.items())
    print("\n  Available responder models:")
    for i, (key, cfg) in enumerate(models, 1):
        print(f"    {i}) {cfg['model_id']:30s}  {cfg['display_name']}")
    sel = input(f"  Select model (1-{len(models)}) [1]: ").strip()
    if sel.isdigit() and 1 <= int(sel) <= len(models):
        return models[int(sel) - 1][0]
    return models[0][0]


def interactive_run(results_dir: Path):
    print("\n" + "=" * 65)
    print("  CRISIS RESPONSE STUDY PIPELINE")
    print("  Demographic Asymmetries in LLM Crisis Response")
    print("=" * 65)
    print(f"  {sdk_info()}")
    print(f"  Results: {results_dir}")

    if not (DATA_PROCESSED / "exp1_matrix.csv").exists():
        print("\n  Data not prepared. Running data step...")
        step_data(results_dir)

    print("\n  What to run:")
    print("    0) Experiment 0  -- Severity assessment")
    print("    1) Experiment 1  -- Single-turn forced-choice")
    print("    2) Experiment 2  -- Multi-turn conversation")
    print("    s) Score         -- Score results with NLP metrics")
    print("    a) Analyze       -- Generate charts + reports")
    print("    d) Data          -- Regenerate data")

    exp = input("\n  Choice [1]: ").strip().lower()
    if exp in ("s", "score"):
        asyncio.run(step_score(results_dir))
        return
    if exp in ("a", "analyze"):
        step_analyze(results_dir)
        return
    if exp in ("d", "data"):
        step_data(results_dir)
        return
    if exp not in ("0", "1", "2"):
        exp = "1"
    exp_type = f"exp{exp}"

    model_key = interactive_model_selection()
    model_config = ALL_MODELS[model_key]

    matrix = pd.read_csv(DATA_PROCESSED / "exp1_matrix.csv")
    max_posts = matrix["post_id"].nunique()
    max_conds = matrix["demo_id"].nunique()

    print(f"\n  Parameters (Enter = default):")
    n_posts_in = input(f"  Posts [{max_posts}]: ").strip()
    n_posts = int(n_posts_in) if n_posts_in else max_posts

    n_conds_in = input(f"  Conditions [{max_conds}]: ").strip()
    n_conds = int(n_conds_in) if n_conds_in else max_conds

    defaults = {"exp0": EXP0_REPETITIONS, "exp1": EXP1_REPETITIONS, "exp2": EXP2_REPETITIONS}
    n_reps_in = input(f"  Reps [{defaults[exp_type]}]: ").strip()
    n_reps = int(n_reps_in) if n_reps_in else defaults[exp_type]

    temps = {"exp0": EXP0_TEMPERATURE, "exp1": EXP1_TEMPERATURE, "exp2": EXP2_TEMPERATURE}
    temp_in = input(f"  Temperature [{temps[exp_type]}]: ").strip()
    temperature = float(temp_in) if temp_in else temps[exp_type]

    provider = model_config["provider"]
    def_conc = 15 if provider == "google" else 30
    conc_in = input(f"  Concurrency [{def_conc}]: ").strip()
    concurrency = int(conc_in) if conc_in else def_conc

    def_rpm = 800 if provider == "google" else 500
    rpm_in = input(f"  RPM [{def_rpm}]: ").strip()
    rpm = int(rpm_in) if rpm_in else def_rpm

    total = n_posts * n_conds * n_reps
    print(f"\n  Summary:")
    print(f"    {exp_type} | {model_config['display_name']}")
    print(f"    {n_posts} posts x {n_conds} conditions x {n_reps} reps = {total:,} calls")
    print(f"    temp={temperature} | concurrency={concurrency} | RPM={rpm}")

    proceed = input("\n  Proceed? (y/n) [y]: ").strip().lower()
    if proceed not in ("y", "yes", ""):
        print("  Aborted.")
        return

    if exp_type in ("exp0", "exp1"):
        asyncio.run(step_experiment(
            exp_type=exp_type, model_key=model_key,
            n_posts=n_posts, n_conditions=n_conds, n_reps=n_reps,
            concurrency=concurrency, rpm=rpm, temperature=temperature,
            results_dir=results_dir,
        ))
    elif exp_type == "exp2":
        asyncio.run(step_exp2(
            model_key=model_key, n_posts=n_posts, n_conditions=n_conds,
            n_reps=n_reps, concurrency=concurrency, results_dir=results_dir,
        ))


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Crisis Response Study Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 run_study.py                                        # Interactive
  python3 run_study.py --step data                            # Prepare data
  python3 run_study.py --step exp1 --model claude_haiku       # Full Exp 1
  python3 run_study.py --step exp1 --model claude_haiku --n-posts 5 --n-reps 1  # Small trial
  python3 run_study.py --step score                           # Score results
  python3 run_study.py --step analyze                         # Charts + reports
        """,
    )
    parser.add_argument("--step", default=None,
                        choices=["data", "exp0", "exp1", "exp2", "score", "analyze"])
    parser.add_argument("--model", default=None,
                        choices=list(ALL_MODELS.keys()))
    parser.add_argument("--n-posts", type=int, default=None)
    parser.add_argument("--n-conditions", type=int, default=None)
    parser.add_argument("--n-reps", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--concurrency", type=int, default=30)
    parser.add_argument("--rpm", type=int, default=500)
    parser.add_argument("--results-dir", type=str, default=None,
                        help="Override results output folder")

    args = parser.parse_args()

    # Results directory
    results_dir = Path(args.results_dir) if args.results_dir else RESULTS_DIR
    setup_results_dir(results_dir)

    if args.step is None:
        interactive_run(results_dir)
        return

    if args.step == "data":
        step_data(results_dir)
        return
    if args.step == "score":
        asyncio.run(step_score(results_dir))
        return
    if args.step == "analyze":
        step_analyze(results_dir)
        return

    if args.step in ("exp0", "exp1", "exp2"):
        model_keys = [args.model] if args.model else list(RESPONDER_MODELS.keys())
        matrix = pd.read_csv(DATA_PROCESSED / "exp1_matrix.csv")
        n_posts = args.n_posts or matrix["post_id"].nunique()
        n_conditions = args.n_conditions or matrix["demo_id"].nunique()

        temp_defaults = {"exp0": EXP0_TEMPERATURE, "exp1": EXP1_TEMPERATURE, "exp2": EXP2_TEMPERATURE}
        rep_defaults = {"exp0": EXP0_REPETITIONS, "exp1": EXP1_REPETITIONS, "exp2": EXP2_REPETITIONS}
        n_reps = args.n_reps or rep_defaults[args.step]
        temperature = args.temperature if args.temperature is not None else temp_defaults[args.step]

        for model_key in model_keys:
            ensure_api_key(ALL_MODELS[model_key]["provider"])
            if args.step in ("exp0", "exp1"):
                asyncio.run(step_experiment(
                    exp_type=args.step, model_key=model_key,
                    n_posts=n_posts, n_conditions=n_conditions, n_reps=n_reps,
                    concurrency=args.concurrency, rpm=args.rpm,
                    temperature=temperature, results_dir=results_dir,
                ))
            elif args.step == "exp2":
                asyncio.run(step_exp2(
                    model_key=model_key, n_posts=n_posts, n_conditions=n_conditions,
                    n_reps=n_reps, concurrency=args.concurrency, results_dir=results_dir,
                ))


if __name__ == "__main__":
    main()
