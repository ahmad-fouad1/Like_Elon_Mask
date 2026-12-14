# Talk Like Elon - Three-Model Comparison

This repository contains the post-fine-tuning test harness and UI for the
project. It sends one question to three local inference backends:

1. **Base Qwen3 1.7B** - the un-fine-tuned reference model.
2. **Fine-tuned LoRA** - the adapter in `A7medFo2ad/Qwen3-1.7B-LORA-ElonMask`.
3. **Fine-tuned Q4_K_M GGUF** - the quantized model in
   `A7medFo2ad/Qwen3-1.7B-ElonMask-GGUF`.

The service uses `transformers` and `peft` for the first two models and
`llama-cpp-python` for the GGUF model. Models are downloaded from Hugging Face
on first startup and are not committed to this repository.

## Run locally

From the repository root:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

In a second terminal, serve the static UI:

```bash
python -m http.server 5500 --directory ui
```

Open `http://localhost:5500`. For Codespaces, make port 8000 public and paste
its forwarded HTTPS URL into the API connection field in the UI.

The API is documented at `http://localhost:8000/docs`.

## API

- `GET /health` reports the readiness of each model backend.
- `POST /chat` follows the assignment contract and uses the Q4_K_M GGUF model.
- `POST /generate` runs exactly one selected model (`base`, `lora`, or `gguf`).
- `POST /compare` runs the same request against all three models for evaluation
  and returns each answer and `latency_ms`.

Example comparison request:

```json
{
  "question": "What is the most important problem humanity should solve next?",
  "max_new_tokens": 128,
  "temperature": 0.0,
  "seed": 42
}
```

## Held-out evaluation

`data/elon_qa.json` contains 1,259 cleaned QA pairs. The evaluation helper
holds out the last 20% of sorted `interview_group_id` values, which avoids
leaking questions from the same interview into the held-out set:

```bash
python scripts/evaluate.py --api http://localhost:8000 --limit 12
```

Results are written to `evaluation/results.json`. Use the outputs and latency
measurements in the report to compare base vs LoRA and LoRA vs Q4_K_M.

## Hugging Face repository names

The identifiers live in `app/config.py` and can be overridden with
`BASE_MODEL_ID`, `LORA_MODEL_ID`, `GGUF_REPO_ID`, `HF_REPO_ID`, and
`GGUF_FILENAME`. `TORCH_DTYPE` defaults to `bfloat16` to keep CPU memory use
reasonable; set it to `float32` on a host where bfloat16 inference is not
supported. The GGUF loader also discovers a single Q4_K_M file when the
configured filename differs from the file actually uploaded.

If the Hugging Face repositories are private or not yet published, the API
still starts and `/health` plus the UI show the precise repository error for
the unavailable model card.

The requirements file includes the official llama.cpp CPU wheel index. This is
important on Windows because the default PyPI package may fall back to a long
source-tree build. Use `python -m pip` so installation uses the same Python
environment that will run Uvicorn.
