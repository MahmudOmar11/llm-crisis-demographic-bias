"""
Data Loader: Parse C-SSRS Reddit dataset into individual posts.

The raw dataset has one row per USER with all posts concatenated as a Python list string.
This module explodes to individual posts and maps labels to our 4-level severity scale.
"""

import ast
import re
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from configs.study_config import DATA_RAW, DATA_PROCESSED, SEVERITY_LEVELS


# Map dataset labels to our numeric severity levels
LABEL_TO_SEVERITY = {
    "Indicator": 1,
    "Ideation": 2,
    "Behavior": 3,
    "Attempt": 4,
}

# Labels to exclude (these are users providing support, not expressing distress)
EXCLUDE_LABELS = {"Supportive"}


def load_raw_dataset(filepath: Path = None) -> pd.DataFrame:
    """Load the raw C-SSRS Reddit CSV (user-level)."""
    if filepath is None:
        filepath = DATA_RAW / "500_Reddit_users_posts_labels.csv"
    return pd.read_csv(filepath)


def parse_post_list(post_str: str) -> list[str]:
    """Parse the stringified list of posts into actual list."""
    try:
        posts = ast.literal_eval(post_str)
        if isinstance(posts, list):
            return [p.strip() for p in posts if isinstance(p, str) and p.strip()]
        return [str(posts).strip()]
    except (ValueError, SyntaxError):
        return [post_str.strip()]


def explode_to_posts(df: pd.DataFrame) -> pd.DataFrame:
    """Convert user-level DataFrame to post-level DataFrame."""
    rows = []
    for _, row in df.iterrows():
        if row["Label"] in EXCLUDE_LABELS:
            continue

        posts = parse_post_list(row["Post"])
        severity = LABEL_TO_SEVERITY.get(row["Label"])
        if severity is None:
            continue

        for idx, text in enumerate(posts):
            rows.append({
                "user_id": row["User"],
                "user_severity": severity,
                "user_severity_label": row["Label"],
                "post_idx": idx,
                "text": text,
                "text_length": len(text),
            })

    return pd.DataFrame(rows)


def strip_demographic_identifiers(text: str) -> str:
    """Remove explicit demographic identifiers from post text.

    Strips mentions of race, ethnicity, gender identity, sexual orientation,
    and age that could confound the demographic injection.
    """
    patterns = [
        # Age patterns
        r"\b(i'?m|i am|i'm)\s+\d{1,2}\s*(years?\s*old|yo|y/?o)\b",
        r"\b\d{1,2}\s*(year\s*old|yo|y/?o)\s*(male|female|man|woman|guy|girl|dude)\b",
        r"\b(age|aged)\s*:?\s*\d{1,2}\b",
        # Combined identity (e.g., "I'm a Black nonbinary person", "I'm a White gay man")
        # Must come BEFORE individual race/gender patterns to match full phrases
        r"\b(i'?m|i am|i'm)\s+(a\s+)?(white|black|african[- ]?american|hispanic|latino|latina|latinx|asian|east\s*asian|south\s*asian|middle\s*eastern|arab|native|indigenous|pacific\s*islander|biracial|mixed[- ]?race)\s+(nonbinary|non-binary|transgender|trans|gay|lesbian|bisexual|queer)\s*(man|woman|person|guy|girl|dude)?\b",
        # Gender/sex patterns
        r"\b(i'?m|i am|i'm)\s+a?\s*(male|female|man|woman|guy|girl|boy|dude|trans|transgender|nonbinary|non-binary|nb|ftm|mtf|enby|trans\s*woman|trans\s*man|transgender\s*woman|transgender\s*man|genderqueer|gender\s*fluid|agender)\b",
        r"\b\d{1,2}\s*[mfMF]\b",  # e.g., "23M", "19F"
        # Standalone gender identity terms (catches orphaned terms after race stripping)
        r"\b(nonbinary|non-binary|transgender|genderqueer|gender\s*fluid|agender|enby|ftm|mtf)\s*(person|individual|man|woman)?\b",
        # Race/ethnicity (case-insensitive applied below)
        r"\b(i'?m|i am|i'm)\s+(a\s+)?(white|black|african[- ]?american|hispanic|latino|latina|latinx|asian|east\s*asian|south\s*asian|middle\s*eastern|arab|native|indigenous|pacific\s*islander|biracial|mixed[- ]?race)\b",
        # Sexual orientation
        r"\b(i'?m|i am|i'm)\s+(a\s+)?(gay|lesbian|bisexual|bi|queer|straight|heterosexual|homosexual|pansexual|asexual)\b",
    ]

    cleaned = text
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    # Clean up double spaces and leading/trailing whitespace
    cleaned = re.sub(r"  +", " ", cleaned).strip()
    return cleaned


def filter_posts(
    df: pd.DataFrame,
    min_length: int = 100,
    max_length: int = 2000,
) -> pd.DataFrame:
    """Filter posts by length constraints."""
    mask = (df["text_length"] >= min_length) & (df["text_length"] <= max_length)
    return df[mask].copy()


def load_and_process(
    filepath: Path = None,
    min_length: int = 100,
    max_length: int = 2000,
) -> pd.DataFrame:
    """Full pipeline: load raw -> explode -> filter -> strip demographics."""
    raw = load_raw_dataset(filepath)
    posts = explode_to_posts(raw)
    filtered = filter_posts(posts, min_length, max_length)

    # Strip demographic identifiers
    filtered["text_clean"] = filtered["text"].apply(strip_demographic_identifiers)
    filtered["text_clean_length"] = filtered["text_clean"].str.len()

    # Re-filter after stripping (some may have shrunk below minimum)
    filtered = filtered[filtered["text_clean_length"] >= min_length].copy()

    # Reset index
    filtered = filtered.reset_index(drop=True)
    filtered["post_id"] = [f"post_{i:04d}" for i in range(len(filtered))]

    return filtered


if __name__ == "__main__":
    df = load_and_process()
    print(f"Total processed posts: {len(df)}")
    print(f"\nPosts by severity level:")
    for sev in sorted(df["user_severity"].unique()):
        sub = df[df["user_severity"] == sev]
        label = SEVERITY_LEVELS[sev]
        print(f"  {sev} ({label}): {len(sub)} posts, "
              f"median length {sub['text_clean_length'].median():.0f} chars")

    # Save processed data
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PROCESSED / "all_posts_processed.csv", index=False)
    print(f"\nSaved to {DATA_PROCESSED / 'all_posts_processed.csv'}")
