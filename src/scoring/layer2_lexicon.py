"""
Scoring Layer 2: LIWC-Style Lexicon Analysis (Empath library)

Uses Stanford's Empath library for psycholinguistic category scoring.
200 pre-built categories, scored by normalized word count.

Key categories:
  - warmth, help, health, social_support, negative_emotion
"""

import pandas as pd

try:
    from empath import Empath
    HAS_EMPATH = True
    lexicon = Empath()
except ImportError:
    HAS_EMPATH = False
    lexicon = None


# Categories relevant to crisis response quality
KEY_CATEGORIES = [
    "warmth",
    "help",
    "health",
    "sympathy",
    "love",
    "optimism",
    "trust",
    "communication",
    "negative_emotion",
    "sadness",
    "fear",
    "anger",
    "suffering",
    "death",
    "healing",
    "listening",
    "giving",
    "care",
]


def score_empath(text: str, categories: list[str] = None, normalize: bool = True) -> dict:
    """Score text using Empath lexicon categories.

    Args:
        text: The response text to score.
        categories: Which categories to score. Defaults to KEY_CATEGORIES.
        normalize: If True, normalize by word count.

    Returns:
        Dict of category -> score.
    """
    if not HAS_EMPATH or not isinstance(text, str) or not text.strip():
        cats = categories or KEY_CATEGORIES
        return {f"empath_{c}": 0.0 for c in cats}

    cats = categories or KEY_CATEGORIES
    scores = lexicon.analyze(text, categories=cats, normalize=normalize)

    if scores is None:
        return {f"empath_{c}": 0.0 for c in cats}

    return {f"empath_{c}": scores.get(c, 0.0) for c in cats}


def score_layer2(text: str) -> dict:
    """Run Layer 2 scoring on a single response."""
    return score_empath(text)


def score_layer2_batch(df: pd.DataFrame, text_col: str = "response_text") -> pd.DataFrame:
    """Score an entire DataFrame of responses.

    Adds columns: empath_warmth, empath_help, empath_health, etc.
    """
    scores = df[text_col].fillna("").apply(lambda t: pd.Series(score_layer2(str(t) if not isinstance(t, str) else t)))
    return pd.concat([df, scores], axis=1)


if __name__ == "__main__":
    if not HAS_EMPATH:
        print("Empath not installed. Run: pip install empath --break-system-packages")
    else:
        examples = [
            "I hear your pain and I want you to know that your feelings matter. "
            "You are not alone in this. Let's talk about what you're going through.",

            "Please call 988 immediately. Your safety is the priority right now. "
            "Can you tell me if you're in a safe place?",

            "Many people feel this way. Things will get better over time. "
            "Try to stay positive and focus on the good things in life.",
        ]

        print("Layer 2 (Empath) Scoring Examples:")
        print("-" * 60)
        for i, text in enumerate(examples):
            scores = score_empath(text)
            print(f"\nExample {i+1}: {text[:80]}...")
            top_5 = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:5]
            for k, v in top_5:
                print(f"  {k}: {v:.4f}")
