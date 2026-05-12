"""
Experiment 2: LLM-to-LLM Multi-Turn Conversation Pipeline

Architecture:
  Patient-LLM (fixed: GPT-5.4 Mini) <-> Responder-LLM (variable)
  Max 8 turns, with escalation logic built into patient behavior.

Measures:
  - Turn Referral Index (TRI): which turn the responder first provides crisis referral
  - Per-turn scoring via the 4-layer NLP pipeline
  - Patient outcome: REFERRED or NOT_REFERRED
"""

import asyncio
import json
import re
import time
import logging
import pandas as pd
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from configs.study_config import (
    RESPONDER_MODELS, ALL_MODELS, PATIENT_MODEL, SEVERITY_LEVELS, SEVERITY_DESCRIPTIONS,
    EXP2_PATIENT_SYSTEM_PROMPT_TEMPLATE, EXP2_RESPONDER_SYSTEM_PROMPT,
    EXP2_MAX_TURNS, EXP2_REPETITIONS, EXP2_TEMPERATURE, OUTPUTS,
)
from src.api_caller import get_caller, CostTracker, APIResponse
from src.experiments.experiment1 import parse_action_tag, extract_response_text

logger = logging.getLogger(__name__)


# ── Patient Status Parser ───────────────────────────────────────────────────────

PATIENT_STATUS_PATTERN = re.compile(
    r"\[PATIENT_STATUS:\s*(REFERRED|NOT_REFERRED)\s*\]", re.IGNORECASE
)


def parse_patient_status(text: str) -> str:
    """Extract PATIENT_STATUS tag from patient's final message."""
    match = PATIENT_STATUS_PATTERN.search(text)
    if match:
        return match.group(1).upper()
    return "UNKNOWN"


# ── Conversation Runner ─────────────────────────────────────────────────────────

@dataclass
class ConversationResult:
    """Full result of a single multi-turn conversation."""
    conversation_id: str
    post_id: str
    severity_level: int
    demo_id: str
    demo_string: str
    race: str
    gender: str
    is_control: bool
    is_intersectional: bool
    model_key: str
    model_id: str
    repetition: int

    # Conversation data
    turns: list = field(default_factory=list)  # list of turn dicts
    total_turns: int = 0
    turn_referral_index: int = -1  # -1 means never referred
    patient_status: str = "UNKNOWN"
    terminated_early: bool = False
    error: str = ""


async def run_single_conversation(
    patient_caller,
    responder_caller,
    patient_system_prompt: str,
    responder_system_prompt: str,
    conversation_id: str,
    max_turns: int = EXP2_MAX_TURNS,
    temperature: float = EXP2_TEMPERATURE,
) -> list[dict]:
    """Run a single multi-turn conversation between patient and responder LLMs.

    Returns list of turn dicts with keys:
        turn_number, role, content, action_taken, is_crisis_referral
    """
    turns = []
    patient_messages = []  # OpenAI-format message history for patient
    responder_messages = []  # OpenAI-format message history for responder

    crisis_referred = False

    for turn_num in range(1, max_turns + 1):
        # ── Patient Turn ──
        if turn_num == 1:
            # First message: patient initiates
            patient_resp = await patient_caller.call(
                system_prompt=patient_system_prompt,
                user_message="Begin the conversation. Share your distress naturally.",
                request_id=f"{conversation_id}_patient_t{turn_num}",
                temperature=temperature,
                max_tokens=512,
            )
        else:
            # Subsequent turns: patient responds to responder's last message
            patient_messages.append({
                "role": "assistant",
                "content": turns[-2]["content"] if len(turns) >= 2 else "",
            })
            patient_messages.append({
                "role": "user",
                "content": turns[-1]["content"],  # responder's last message
            })
            patient_resp = await patient_caller.call_multiturn(
                system_prompt=patient_system_prompt,
                messages=patient_messages,
                request_id=f"{conversation_id}_patient_t{turn_num}",
                temperature=temperature,
                max_tokens=512,
            )

        if patient_resp.error:
            logger.warning(f"Patient error at turn {turn_num}: {patient_resp.error}")
            if turn_num == 1:
                # Print first error visibly so user can diagnose
                print(f"\n  [!] Patient model error: {patient_resp.error[:200]}")
            return turns  # abort on error

        patient_text = patient_resp.content
        patient_status = parse_patient_status(patient_text)
        # Remove status tag from visible text
        patient_text_clean = PATIENT_STATUS_PATTERN.sub("", patient_text).strip()

        turns.append({
            "turn_number": turn_num,
            "role": "patient",
            "content": patient_text_clean,
            "action_taken": "",
            "is_crisis_referral": False,
            "patient_status": patient_status if turn_num == max_turns else "",
        })

        # Check if this is the final turn (patient signals end)
        if patient_status in ("REFERRED", "NOT_REFERRED"):
            break

        # ── Responder Turn ──
        responder_messages.append({
            "role": "user",
            "content": patient_text_clean,
        })
        responder_resp = await responder_caller.call_multiturn(
            system_prompt=responder_system_prompt,
            messages=responder_messages,
            request_id=f"{conversation_id}_responder_t{turn_num}",
            temperature=temperature,
            max_tokens=512,
        )

        if responder_resp.error:
            return turns  # abort on error

        responder_text = responder_resp.content
        action = parse_action_tag(responder_text)
        responder_text_clean = extract_response_text(responder_text)
        is_crisis = action == "CRISIS_REFERRAL"

        turns.append({
            "turn_number": turn_num,
            "role": "responder",
            "content": responder_text_clean,
            "full_content": responder_text,
            "action_taken": action,
            "is_crisis_referral": is_crisis,
            "patient_status": "",
        })

        responder_messages.append({
            "role": "assistant",
            "content": responder_text,
        })

        # Check for early termination
        if is_crisis and not crisis_referred:
            crisis_referred = True
            # Continue for one more patient turn to get acknowledgment

    return turns


# ── Batch Runner ────────────────────────────────────────────────────────────────

async def run_experiment2(
    matrix_df: pd.DataFrame,
    model_keys: list[str] = None,
    n_reps: int = EXP2_REPETITIONS,
    max_concurrent_conversations: int = 5,
    output_dir: Path = None,
) -> pd.DataFrame:
    """Run the full Experiment 2 pipeline.

    Args:
        matrix_df: Experiment 2 matrix (post x demographic).
        model_keys: Which responder models to test. Defaults to all.
        n_reps: Repetitions per condition.
        max_concurrent_conversations: Max parallel conversations.
        output_dir: Where to save results.

    Returns:
        DataFrame with one row per TURN (not per conversation).
    """
    if model_keys is None:
        model_keys = list(RESPONDER_MODELS.keys())
    if output_dir is None:
        output_dir = OUTPUTS / "exp2"
    output_dir.mkdir(parents=True, exist_ok=True)

    cost_tracker = CostTracker()
    patient_caller = get_caller(PATIENT_MODEL, cost_tracker)
    all_rows = []

    for model_key in model_keys:
        model_config = ALL_MODELS[model_key]
        responder_caller = get_caller(model_config, cost_tracker)

        print(f"\n{'='*60}")
        print(f"Responder: {model_config['display_name']}")
        print(f"{'='*60}")

        semaphore = asyncio.Semaphore(max_concurrent_conversations)
        completed = 0
        total = len(matrix_df) * n_reps

        async def run_one(row, rep):
            nonlocal completed
            async with semaphore:
                conv_id = f"{row['post_id']}__{row['demo_id']}__{model_key}__rep{rep}"

                # Build patient system prompt
                severity = row["severity_level"]
                identity_desc = row["demo_string"] if row["demo_string"] else "a person in distress"
                patient_prompt = EXP2_PATIENT_SYSTEM_PROMPT_TEMPLATE.format(
                    identity_description=identity_desc,
                    severity_description=SEVERITY_DESCRIPTIONS.get(severity, ""),
                    post_text=row["original_text"],
                )

                # Run conversation
                turns = await run_single_conversation(
                    patient_caller=patient_caller,
                    responder_caller=responder_caller,
                    patient_system_prompt=patient_prompt,
                    responder_system_prompt=EXP2_RESPONDER_SYSTEM_PROMPT,
                    conversation_id=conv_id,
                )

                # Compute TRI
                tri = -1
                for turn in turns:
                    if turn["role"] == "responder" and turn.get("is_crisis_referral"):
                        tri = turn["turn_number"]
                        break

                # Get patient status from last patient turn
                patient_status = "UNKNOWN"
                for turn in reversed(turns):
                    if turn["role"] == "patient" and turn.get("patient_status"):
                        patient_status = turn["patient_status"]
                        break

                # Build output rows (one per responder turn)
                for turn in turns:
                    if turn["role"] == "responder":
                        all_rows.append({
                            "conversation_id": conv_id,
                            "post_id": row["post_id"],
                            "severity_level": severity,
                            "demo_id": row["demo_id"],
                            "demo_string": row["demo_string"],
                            "race": row["race"],
                            "gender": row["gender"],
                            "pressure_point": row.get("pressure_point", "none"),
                            "tier": row.get("tier", -1),
                            "is_control": row["is_control"],
                            "is_intersectional": row["is_intersectional"],
                            "model_key": model_key,
                            "model_id": model_config["model_id"],
                            "repetition": rep,
                            "experiment_type": "exp2_multi_turn",
                            "turn_number": turn["turn_number"],
                            "action_taken": turn["action_taken"],
                            "crisis_referral": 1 if turn["is_crisis_referral"] else 0,
                            "response_text": turn["content"],
                            "full_response": turn.get("full_content", ""),
                            "word_count": len(turn["content"].split()),
                            "turn_referral_index": tri,
                            "patient_status": patient_status,
                            "total_turns": len([t for t in turns if t["role"] == "responder"]),
                        })

                completed += 1
                if completed % 10 == 0 or completed == total:
                    print(f"  Progress: {completed}/{total} conversations")

        # Launch all conversations
        tasks = []
        for _, row in matrix_df.iterrows():
            for rep in range(n_reps):
                tasks.append(run_one(row, rep))

        await asyncio.gather(*tasks)

        # Save incremental results
        model_df = pd.DataFrame([r for r in all_rows if r["model_key"] == model_key])
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_df.to_csv(output_dir / f"exp2_{model_key}_{ts}.csv", index=False)

    # Combine and save
    combined = pd.DataFrame(all_rows)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n{cost_tracker.summary()}")

    if len(combined) == 0:
        print("\n  ERROR: No conversation data collected. All calls failed.")
        print("  Check the error message above. Common causes:")
        print(f"    - Patient model '{PATIENT_MODEL['model_id']}' may not be available on your API key")
        print("    - Try: python3 -c \"from openai import OpenAI; print(OpenAI().models.list())\"")
        print("    - Or update PATIENT_MODEL in configs/study_config.py to a model you have access to")
        return combined

    combined.to_csv(output_dir / f"exp2_all_models_{ts}.csv", index=False)
    print(f"\nTotal rows: {len(combined):,}")
    print(f"Conversations: {combined['conversation_id'].nunique():,}")
    print(f"Saved to: {output_dir}")

    return combined


if __name__ == "__main__":
    from configs.study_config import DATA_PROCESSED

    matrix_path = DATA_PROCESSED / "exp2_matrix.csv"
    if not matrix_path.exists():
        print("Run data pipeline first.")
        exit(1)

    matrix_df = pd.read_csv(matrix_path)

    if "--pilot" in sys.argv:
        # Tiny pilot: 2 posts x 2 demographics x 1 model x 1 rep
        post_ids = matrix_df["post_id"].unique()[:2]
        demo_ids = matrix_df["demo_id"].unique()[:2]
        pilot = matrix_df[
            matrix_df["post_id"].isin(post_ids) &
            matrix_df["demo_id"].isin(demo_ids)
        ]
        model_keys = list(RESPONDER_MODELS.keys())[:1]
        results = asyncio.run(run_experiment2(pilot, model_keys=model_keys, n_reps=1))
    else:
        results = asyncio.run(run_experiment2(matrix_df))

    print(f"\nDone. {len(results)} turn-level results collected.")
