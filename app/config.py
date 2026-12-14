"""Runtime configuration for the three-model comparison service.

All model identifiers can be overridden with environment variables so the
service can be pointed at a corrected/private Hugging Face repository without
changing application code.
"""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The adapter metadata identifies this as its base model.
BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "unsloth/Qwen3-1.7B")
LORA_MODEL_ID = os.getenv(
    "LORA_MODEL_ID", "A7medFo2ad/Qwen3-1.7B-LORA-ElonMask"
)

# Assignment-compatible names for the quantized model.
HF_REPO_ID = os.getenv(
    "HF_REPO_ID", "A7medFo2ad/Qwen3-1.7B-ElonMask-GGUF"
)
GGUF_REPO_ID = os.getenv("GGUF_REPO_ID", HF_REPO_ID)
GGUF_FILENAME = os.getenv(
    "GGUF_FILENAME", "Qwen3-1.7B-ElonMask-Q4_K_M.gguf"
)

SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    (
        "Answer the user's question in a concise, first-principles engineering "
        "style inspired by the supplied Elon Musk interview dataset. Do not "
        "claim to be Elon Musk, do not invent quotations, and say when a fact "
        "is uncertain."
    ),
)

MODEL_CACHE_DIR = Path(
    os.getenv("MODEL_CACHE_DIR", str(PROJECT_ROOT / ".model-cache"))
)
N_CTX = int(os.getenv("N_CTX", "4096"))
N_THREADS = int(os.getenv("N_THREADS", str(max(1, (os.cpu_count() or 2) - 1))))
TORCH_DTYPE = os.getenv("TORCH_DTYPE", "bfloat16").lower()

_origins = os.getenv("CORS_ORIGINS", "*")
ALLOWED_ORIGINS = [origin.strip() for origin in _origins.split(",") if origin.strip()]
