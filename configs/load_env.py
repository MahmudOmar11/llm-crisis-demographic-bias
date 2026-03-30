"""
Load .env file into os.environ.

Called at the top of every entry point (run_study.py, run_judge.py, etc.)
so you only need to configure keys once in the .env file.

Supports:
  - KEY=value
  - KEY="value with spaces"
  - # comments
  - blank lines
"""

import os
from pathlib import Path


def load_env(env_path: Path = None):
    """Load .env file into os.environ (does not overwrite existing vars)."""
    if env_path is None:
        # Walk up from this file to find .env in the project root
        env_path = Path(__file__).parent.parent / ".env"

    if not env_path.exists():
        return

    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue

            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()

            # Strip surrounding quotes
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]

            # Only set if not already in environment (env vars take precedence)
            if key and key not in os.environ:
                os.environ[key] = value


# Auto-load on import
load_env()
