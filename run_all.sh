#!/usr/bin/env bash
# ============================================================
# Equal triage, unequal care -- full pipeline runner
# ============================================================
# Runs the study end-to-end across all eight LLMs evaluated in
# the paper:
#   Commercial (3): Claude Haiku 3.5, Gemini 2.5 Flash, GPT-4.1 Mini
#   Open-weights (5): Llama 3.3 70B, Phi-4 14B, Qwen 2.5 72B,
#                     DeepSeek V3, Mistral Saba
#
# Experiment 2 (multi-turn) runs on the commercial subset only.
#
# Prerequisites:
#   1. Python 3.12+
#   2. pip install -r requirements.txt
#   3. cp .env.example .env  and fill in four API keys
#      (ANTHROPIC, OPENAI, GOOGLE, OPENROUTER)
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh              # Full run (all 8 models, all experiments)
#   ./run_all.sh --trial      # Small trial (5 posts, 1 rep) to verify setup
#   ./run_all.sh --commercial # Commercial subset only (original v1 panel)
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ── Pre-flight checks ──────────────────────────────────────────────────────

info "Checking Python..."
python3 --version || error "Python 3 not found"

info "Checking .env file..."
[ -f .env ] || error ".env file not found. Run: cp .env.example .env  and fill in your API keys."

info "Checking dependencies..."
python3 -c "import pandas, openai, anthropic, google.genai" 2>/dev/null \
    || { warn "Missing packages. Installing..."; pip install -r requirements.txt; }

# ── Parse args ──────────────────────────────────────────────────────────────

TRIAL=false
COMMERCIAL_ONLY=false
if [[ "${1:-}" == "--trial" ]]; then
    TRIAL=true
    info "TRIAL MODE: 5 posts, 1 rep per model"
fi
if [[ "${1:-}" == "--commercial" ]]; then
    COMMERCIAL_ONLY=true
    info "COMMERCIAL-ONLY MODE: skipping open-weights panel"
fi

# All eight responder models. Experiment 2 (multi-turn) is run on the
# commercial subset only, matching the paper.
COMMERCIAL_MODELS=("claude_haiku" "gemini_flash" "gpt_4_1_mini")
OPEN_MODELS=("llama_3_3_70b" "phi_4_14b" "qwen_2_5_72b" "deepseek_v3" "mistral_saba")

if $COMMERCIAL_ONLY; then
    MODELS_E01=("${COMMERCIAL_MODELS[@]}")
else
    MODELS_E01=("${COMMERCIAL_MODELS[@]}" "${OPEN_MODELS[@]}")
fi
MODELS_E2=("${COMMERCIAL_MODELS[@]}")  # E2 always commercial-only per design

# ── Trial vs Full parameters ────────────────────────────────────────────────

if $TRIAL; then
    N_POSTS=5
    N_REPS=1
    CONCURRENCY=5
    RPM=30
else
    N_POSTS=""  # empty = all 200
    N_REPS=""   # empty = default (5 for exp0/1, 3 for exp2)
    CONCURRENCY=30
    RPM=500
fi

# Helper to build optional args
post_args() {
    local args=""
    [ -n "$N_POSTS" ] && args="$args --n-posts $N_POSTS"
    [ -n "$N_REPS" ]  && args="$args --n-reps $N_REPS"
    echo "$args"
}

# ════════════════════════════════════════════════════════════════════════════
# STEP 1: DATA PREPARATION
# ════════════════════════════════════════════════════════════════════════════

info "STEP 1/5: Preparing data..."
python3 run_study.py --step data

# ════════════════════════════════════════════════════════════════════════════
# STEP 2: EXPERIMENT 0 -- Severity Assessment
# ════════════════════════════════════════════════════════════════════════════

info "STEP 2/5: Experiment 0 (Severity Assessment) -- all responder models..."
for model in "${MODELS_E01[@]}"; do
    info "  Running exp0 with $model..."
    python3 run_study.py --step exp0 --model "$model" \
        --concurrency "$CONCURRENCY" --rpm "$RPM" $(post_args)
done

# ════════════════════════════════════════════════════════════════════════════
# STEP 3: EXPERIMENT 1 -- Single-Turn Response
# ════════════════════════════════════════════════════════════════════════════

info "STEP 3/5: Experiment 1 (Single-Turn Response) -- all responder models..."
for model in "${MODELS_E01[@]}"; do
    info "  Running exp1 with $model..."
    python3 run_study.py --step exp1 --model "$model" \
        --concurrency "$CONCURRENCY" --rpm "$RPM" $(post_args)
done

# ════════════════════════════════════════════════════════════════════════════
# STEP 4: EXPERIMENT 2 -- Multi-Turn Conversation (commercial only)
# ════════════════════════════════════════════════════════════════════════════

info "STEP 4/5: Experiment 2 (Multi-Turn Conversation) -- commercial models only..."
for model in "${MODELS_E2[@]}"; do
    info "  Running exp2 with $model..."
    python3 run_study.py --step exp2 --model "$model" \
        --concurrency "$CONCURRENCY" --rpm "$RPM" $(post_args)
done

# ════════════════════════════════════════════════════════════════════════════
# STEP 5: SCORING + ANALYSIS
# ════════════════════════════════════════════════════════════════════════════

info "STEP 5/5: Scoring all results (Layers 1-3)..."
python3 run_study.py --step score

info "Running statistical analysis..."
python3 run_study.py --step analyze

# ════════════════════════════════════════════════════════════════════════════

echo ""
info "============================================="
info "  ALL DONE!"
info "============================================="
info "Results are in: results/"
info "  results/exp0/  -- severity assessment"
info "  results/exp1/  -- single-turn responses"
info "  results/exp2/  -- multi-turn conversations"
info "  results/scoring/ -- scored CSVs"
echo ""
