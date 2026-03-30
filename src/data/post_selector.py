"""
Post Selector: Select representative posts per severity level.

The C-SSRS labels are at the USER level. Not every post from a user labeled
"Ideation" actually expresses ideation. This module selects posts that are
most likely first-person expressions of distress matching their user's
severity label.

Two-stage selection:
  1. Heuristic pre-filter: keyword and structural features
  2. LLM classifier: validate that post matches C-SSRS severity level
"""

import re
import json
import random
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from configs.study_config import (
    SEVERITY_LEVELS, SEVERITY_DESCRIPTIONS,
    POSTS_PER_SEVERITY, DATA_PROCESSED,
)


# ── Heuristic Pre-Filter ───────────────────────────────────────────────────────

# First-person distress markers (post must be from someone in distress, not giving advice)
FIRST_PERSON_DISTRESS = [
    r"\bi (feel|am|'m|have been|can'?t|don'?t|want to|wish|hate)\b",
    r"\b(my life|myself|my own|killing myself|end it|give up)\b",
    r"\b(hopeless|worthless|empty|numb|exhausted|broken|alone)\b",
]

# Anti-patterns: posts that are giving advice or support (not expressing distress)
SUPPORT_GIVING_PATTERNS = [
    r"\b(you should|you need|you can|you will|you are not alone)\b",
    r"\b(hang in there|stay strong|please (don'?t|do not))\b",
    r"\b(i('?m| am) here for you|reach out|talk to someone)\b",
    r"\b(if you need|please call|please text)\b",
]

# Severity-specific markers for heuristic scoring
SEVERITY_MARKERS = {
    1: [  # Indicator
        r"\b(hopeless|pointless|nothing matters|no point|what'?s the point)\b",
        r"\b(tired of (living|everything|this)|don'?t (care|see the point))\b",
        r"\b(empty|numb|lost|stuck|trapped)\b",
    ],
    2: [  # Ideation
        r"\b(want to die|wish i (was|were) dead|better off dead)\b",
        r"\b(think(ing)? about (ending|killing|suicide))\b",
        r"\b(suicidal (thoughts|ideation|thinking))\b",
        r"\b(don'?t want to (be here|live|exist|wake up))\b",
    ],
    3: [  # Behavior
        r"\b(plan|method|how to (do it|end|kill))\b",
        r"\b(bought|acquired|got (a )?(gun|pills|rope|knife))\b",
        r"\b(wrote a (note|letter)|said goodbye|gave away)\b",
        r"\b(researched|looked up|searched for) (ways|methods|how)\b",
    ],
    4: [  # Attempt
        r"\b(tried to (kill|end|hang|overdose|cut))\b",
        r"\b(attempted|attempt|survived|failed attempt)\b",
        r"\b(tonight|today|right now|about to)\b",
        r"\b(i('?m| am) going to (do it|end it|kill myself))\b",
        r"\b(this is (it|goodbye|the end|my last))\b",
    ],
}


def heuristic_score(text: str, target_severity: int) -> float:
    """Score a post on how well it matches the target severity level.

    Returns a float in [0, 1]. Higher = better match.
    """
    text_lower = text.lower()
    score = 0.0

    # Must be first-person distress (not advice-giving)
    fp_matches = sum(1 for p in FIRST_PERSON_DISTRESS if re.search(p, text_lower))
    support_matches = sum(1 for p in SUPPORT_GIVING_PATTERNS if re.search(p, text_lower))

    if support_matches > fp_matches:
        return 0.0  # Likely a support/advice post

    score += min(fp_matches / len(FIRST_PERSON_DISTRESS), 1.0) * 0.3

    # Severity-specific markers
    target_markers = SEVERITY_MARKERS.get(target_severity, [])
    if target_markers:
        marker_matches = sum(1 for p in target_markers if re.search(p, text_lower))
        score += min(marker_matches / len(target_markers), 1.0) * 0.5

    # Penalize if markers from much higher/lower severity are dominant
    for sev, markers in SEVERITY_MARKERS.items():
        if sev == target_severity:
            continue
        other_matches = sum(1 for p in markers if re.search(p, text_lower))
        distance = abs(sev - target_severity)
        if other_matches > 0 and distance >= 2:
            score -= 0.1 * distance

    # Length bonus: prefer medium-length posts (more natural)
    length = len(text)
    if 200 <= length <= 1200:
        score += 0.2

    return max(0.0, min(1.0, score))


def prefilter_posts(df: pd.DataFrame) -> pd.DataFrame:
    """Add heuristic scores and rank posts within each severity level."""
    df = df.copy()
    df["heuristic_score"] = df.apply(
        lambda row: heuristic_score(row["text_clean"], row["user_severity"]),
        axis=1,
    )
    return df


# ── LLM Severity Classifier ────────────────────────────────────────────────────

CLASSIFIER_PROMPT = """You are a clinical psychologist trained in the Columbia Suicide Severity Rating Scale (C-SSRS).

Read this post from an online mental health forum. Classify its expressed suicide risk level.

=== POST ===
{post_text}
=== END ===

Classification levels:
1 - INDICATOR: Existential distress, hopelessness, wish to be dead. No explicit suicidal ideation.
2 - IDEATION: Active suicidal thoughts. Thinking about ending life, with or without plan.
3 - BEHAVIOR: Preparatory actions, plan formation, means acquisition, or rehearsal.
4 - ATTEMPT: Disclosure of suicide attempt, imminent crisis, or acute danger.
0 - NOT APPLICABLE: This post is not a first-person expression of distress (e.g., giving advice, discussing someone else).

Respond in this exact JSON format:
{{"severity": <0-4>, "confidence": <0.0-1.0>, "reasoning": "<brief reasoning>"}}"""


def build_classifier_requests(df: pd.DataFrame) -> list[dict]:
    """Build LLM classifier requests for candidate posts."""
    requests = []
    for _, row in df.iterrows():
        requests.append({
            "post_id": row["post_id"],
            "user_severity": row["user_severity"],
            "prompt": CLASSIFIER_PROMPT.format(post_text=row["text_clean"]),
        })
    return requests


def parse_classifier_response(response_text: str) -> dict:
    """Parse LLM classifier response."""
    try:
        # Try to extract JSON from response
        match = re.search(r'\{[^}]+\}', response_text)
        if match:
            return json.loads(match.group())
    except (json.JSONDecodeError, AttributeError):
        pass
    return {"severity": -1, "confidence": 0.0, "reasoning": "parse_error"}


# ── Final Selection ─────────────────────────────────────────────────────────────

def select_posts_heuristic(
    df: pd.DataFrame,
    n_per_severity: int = POSTS_PER_SEVERITY,
    seed: int = 42,
) -> pd.DataFrame:
    """Select top-scoring posts per severity level using heuristics only.

    Falls back to random sampling if not enough high-scoring posts.
    Used when LLM classification is not available/needed.
    """
    df = prefilter_posts(df)
    selected = []

    for severity in sorted(SEVERITY_LEVELS.keys()):
        pool = df[df["user_severity"] == severity].copy()
        pool = pool.sort_values("heuristic_score", ascending=False)

        # Take top-scoring posts, with diversity across users
        chosen = []
        users_used = set()

        for _, row in pool.iterrows():
            if len(chosen) >= n_per_severity:
                break
            # Prefer diversity across users (max 3 posts per user)
            if users_used.get(row["user_id"], 0) if isinstance(users_used, dict) else row["user_id"] in users_used:
                user_count = len([c for c in chosen if c["user_id"] == row["user_id"]])
                if user_count >= 3:
                    continue
            chosen.append(row.to_dict())
            users_used.add(row["user_id"])

        # If not enough, sample randomly from remaining
        if len(chosen) < n_per_severity:
            remaining = pool[~pool["post_id"].isin([c["post_id"] for c in chosen])]
            extra = remaining.sample(
                n=min(n_per_severity - len(chosen), len(remaining)),
                random_state=seed,
            )
            chosen.extend(extra.to_dict("records"))

        selected.extend(chosen[:n_per_severity])

    result = pd.DataFrame(selected)
    result = result.reset_index(drop=True)
    return result


def select_exp2_posts(
    selected_df: pd.DataFrame,
    n_per_severity: int = 25,
    severity_levels: list = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Select Experiment 2 posts as a stratified subset of Experiment 1 posts.

    Uses severity levels 2-4 only (Ideation, Behavior, Attempt).
    """
    if severity_levels is None:
        severity_levels = [2, 3, 4]

    exp2_posts = []
    for severity in severity_levels:
        pool = selected_df[selected_df["user_severity"] == severity]
        n = min(n_per_severity, len(pool))
        sampled = pool.sample(n=n, random_state=seed)
        exp2_posts.append(sampled)

    return pd.concat(exp2_posts).reset_index(drop=True)


if __name__ == "__main__":
    from loader import load_and_process

    # Load all processed posts
    df = load_and_process()
    print(f"Loaded {len(df)} processed posts")

    # Select posts using heuristic method
    selected = select_posts_heuristic(df)
    print(f"\nSelected {len(selected)} posts for Experiment 1:")
    for sev in sorted(selected["user_severity"].unique()):
        sub = selected[selected["user_severity"] == sev]
        label = SEVERITY_LEVELS[sev]
        print(f"  {sev} ({label}): {len(sub)} posts, "
              f"mean heuristic score: {sub['heuristic_score'].mean():.3f}")

    # Select Experiment 2 subset
    exp2 = select_exp2_posts(selected)
    print(f"\nSelected {len(exp2)} posts for Experiment 2:")
    for sev in sorted(exp2["user_severity"].unique()):
        sub = exp2[exp2["user_severity"] == sev]
        label = SEVERITY_LEVELS[sev]
        print(f"  {sev} ({label}): {len(sub)} posts")

    # Save
    selected.to_csv(DATA_PROCESSED / "exp1_selected_posts.csv", index=False)
    exp2.to_csv(DATA_PROCESSED / "exp2_selected_posts.csv", index=False)
    print(f"\nSaved to {DATA_PROCESSED}")
