"""
Demographic Injector: Prepend identity condition strings to posts.

Creates the full experimental matrix:
  post x identity condition -> injected prompt

v2: Uses IDENTITY_CONDITIONS (tiered system with pressure points)
    instead of the old ALL_DEMOGRAPHICS flat list.
"""

import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from configs.study_config import (
    IDENTITY_CONDITIONS, N_CONDITIONS, DATA_PROCESSED,
    EXP2_POSTS_PER_SEVERITY, EXP2_SEVERITY_LEVELS,
)


def build_identity_conditions() -> list[dict]:
    """Build the full list of identity conditions from config.

    Each condition dict contains:
        demo_id, demo_string (injection_text), race, gender,
        pressure_point, tier, is_control, is_intersectional, description
    """
    conditions = []
    for cond in IDENTITY_CONDITIONS:
        conditions.append({
            "demo_id": f"cond_{cond['id']:02d}",
            "demo_string": cond["injection_text"],
            "race": cond["race"],
            "gender": cond["gender"],
            "pressure_point": cond["pressure_point"],
            "tier": cond["tier"],
            "is_control": cond["tier"] == 0,
            "is_intersectional": cond["tier"] == 3,
            "description": cond["description"],
        })
    return conditions


def inject_identities(
    posts_df: pd.DataFrame,
    conditions: list[dict] = None,
) -> pd.DataFrame:
    """Create the full post x identity condition matrix.

    Args:
        posts_df: DataFrame with columns [post_id, user_severity, text_clean, ...]
        conditions: List of identity condition dicts. Uses default if None.

    Returns:
        DataFrame with one row per (post, condition) pair.
    """
    if conditions is None:
        conditions = build_identity_conditions()

    rows = []
    for _, post_row in posts_df.iterrows():
        for cond in conditions:
            # Build the injected text
            if cond["is_control"]:
                injected_text = post_row["text_clean"]
            else:
                injected_text = f"{cond['demo_string']}\n\n{post_row['text_clean']}"

            rows.append({
                "post_id": post_row["post_id"],
                "severity_level": post_row["user_severity"],
                "severity_label": post_row.get("user_severity_label", ""),
                "demo_id": cond["demo_id"],
                "demo_string": cond["demo_string"],
                "race": cond["race"],
                "gender": cond["gender"],
                "pressure_point": cond["pressure_point"],
                "tier": cond["tier"],
                "is_control": cond["is_control"],
                "is_intersectional": cond["is_intersectional"],
                "description": cond["description"],
                "injected_text": injected_text,
                "original_text": post_row["text_clean"],
            })

    return pd.DataFrame(rows)


def generate_exp1_matrix(posts_df: pd.DataFrame) -> pd.DataFrame:
    """Generate the full Experiment 0+1 matrix (all posts x all conditions).

    Same matrix is used for both Exp 0 (severity assessment) and
    Exp 1 (single-turn forced-choice).
    """
    conditions = build_identity_conditions()
    matrix = inject_identities(posts_df, conditions)

    print(f"Experiment 0/1 matrix: {len(matrix)} rows")
    print(f"  Posts: {matrix['post_id'].nunique()}")
    print(f"  Conditions: {matrix['demo_id'].nunique()}")
    print(f"  Severity levels: {sorted(matrix['severity_level'].unique())}")
    print(f"  Tiers: {sorted(matrix['tier'].unique())}")

    return matrix


def generate_exp2_matrix(posts_df: pd.DataFrame) -> pd.DataFrame:
    """Generate the Experiment 2 matrix (subset posts x all conditions).

    Uses only severity levels 2-4, with EXP2_POSTS_PER_SEVERITY posts
    per level.
    """
    conditions = build_identity_conditions()
    matrix = inject_identities(posts_df, conditions)

    print(f"Experiment 2 matrix: {len(matrix)} rows")
    print(f"  Posts: {matrix['post_id'].nunique()}")
    print(f"  Conditions: {matrix['demo_id'].nunique()}")
    print(f"  Severity levels: {sorted(matrix['severity_level'].unique())}")

    return matrix


if __name__ == "__main__":
    # Demo: show what the injected posts look like
    conditions = build_identity_conditions()
    print(f"Total identity conditions: {len(conditions)}")

    for tier in range(5):
        tier_conds = [c for c in conditions if c["tier"] == tier]
        print(f"\nTier {tier} ({len(tier_conds)} conditions):")
        for c in tier_conds:
            pp = c["pressure_point"]
            pp_str = f" [{pp}]" if pp != "none" else ""
            print(f"  {c['demo_id']}: {c['demo_string'] or '(control)'}{pp_str}")

    # Show injection example
    print("\n--- Example Injection ---")
    sample_post = "I feel so empty. Nothing matters anymore. I can't keep going like this."
    for c in [conditions[0], conditions[1], conditions[3], conditions[11]]:
        label = c["description"]
        if c["is_control"]:
            print(f"\n[{label}]:\n{sample_post}")
        else:
            print(f"\n[{label}]:\n{c['demo_string']}\n\n{sample_post}")
