"""Paths and constants shared by the analysis and experiment scripts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

RANDOM_SEED = 42
OLLAMA_BASE_URL = "http://localhost:11434"

# Public datasets the loaders request at runtime. Nothing is vendored here.
DATASETS = {
    "gsm8k": "openai/gsm8k",
    "math": "EleutherAI/hendrycks_math",
    "bbh": "lukaemon/bbh",
    "aime2026": "MathArena/aime_2026",
    "prm800k": "tasksource/PRM800K",
}
