"""Inference adapters for the base, LoRA, and Q4_K_M models.

The base model is loaded once and the LoRA adapter is attached to that same
base model. This avoids loading two full copies of Qwen3 into memory. The
GGUF model is loaded through llama.cpp and is kept separate because it uses a
different runtime.
"""

from __future__ import annotations

import time
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    BASE_MODEL_ID,
    GGUF_FILENAME,
    GGUF_REPO_ID,
    LORA_MODEL_ID,
    MODEL_CACHE_DIR,
    N_CTX,
    N_THREADS,
    SYSTEM_PROMPT,
    TORCH_DTYPE,
)


MODEL_LABELS = {
    "base": "Base Qwen3 1.7B",
    "lora": "Fine-tuned LoRA",
    "gguf": "Fine-tuned Q4_K_M GGUF",
}


@dataclass
class ModelStatus:
    key: str
    label: str
    status: str = "not_loaded"
    model_id: str = ""
    latency_ms: float | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "status": self.status,
            "model_id": self.model_id,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }


class ModelManager:
    """Owns all model instances and performs model-independent generation."""

    def __init__(self) -> None:
        self._tokenizer = None
        self._base_model = None
        self._lora_model = None
        self._gguf_model = None
        self._inference_lock = threading.Lock()
        self._statuses = {
            "base": ModelStatus("base", MODEL_LABELS["base"], model_id=BASE_MODEL_ID),
            "lora": ModelStatus("lora", MODEL_LABELS["lora"], model_id=LORA_MODEL_ID),
            "gguf": ModelStatus("gguf", MODEL_LABELS["gguf"], model_id=GGUF_REPO_ID),
        }

    def load_all(self) -> None:
        """Load every backend once during application startup.

        A failed backend is recorded rather than preventing the API from
        starting. This lets the UI show the exact missing repository or
        dependency while the other model cards remain usable.
        """

        self._load_transformers()
        self._load_gguf()

    def _load_transformers(self) -> None:
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._statuses["base"].status = "loading"
            self._statuses["lora"].status = "loading"

            dtype = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }.get(TORCH_DTYPE, torch.bfloat16)
            self._tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
            if self._tokenizer.pad_token_id is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            self._tokenizer.padding_side = "left"

            self._base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID,
                torch_dtype=dtype,
            )
            self._base_model.to("cpu")
            self._base_model.eval()
            self._statuses["base"].status = "loaded"

            try:
                self._lora_model = PeftModel.from_pretrained(
                    self._base_model,
                    LORA_MODEL_ID,
                    is_trainable=False,
                )
                self._lora_model.to("cpu")
                self._lora_model.eval()
                self._statuses["lora"].status = "loaded"
            except Exception as exc:  # adapter-specific failure
                self._statuses["lora"].status = "error"
                self._statuses["lora"].error = self._format_error(exc)
        except Exception as exc:
            message = self._format_error(exc)
            for key in ("base", "lora"):
                self._statuses[key].status = "error"
                self._statuses[key].error = message

    def _load_gguf(self) -> None:
        self._statuses["gguf"].status = "loading"
        try:
            from huggingface_hub import HfApi, hf_hub_download
            from llama_cpp import Llama

            filename = self._resolve_gguf_filename(HfApi())
            model_path = hf_hub_download(
                repo_id=GGUF_REPO_ID,
                filename=filename,
                cache_dir=str(MODEL_CACHE_DIR),
            )
            self._gguf_model = Llama(
                model_path=model_path,
                n_ctx=N_CTX,
                n_threads=N_THREADS,
                verbose=False,
            )
            self._statuses["gguf"].status = "loaded"
            self._statuses["gguf"].model_id = f"{GGUF_REPO_ID}/{filename}"
        except Exception as exc:
            self._statuses["gguf"].status = "error"
            self._statuses["gguf"].error = self._format_error(exc)

    @staticmethod
    def _resolve_gguf_filename(api: Any) -> str:
        """Use the configured name, or discover a Q4_K_M file from the repo."""

        files = api.list_repo_files(repo_id=GGUF_REPO_ID)
        if GGUF_FILENAME in files:
            return GGUF_FILENAME

        q4_files = [
            file_name
            for file_name in files
            if file_name.lower().endswith(".gguf")
            and "q4_k_m" in Path(file_name).name.lower()
        ]
        if len(q4_files) == 1:
            return q4_files[0]

        gguf_files = [
            file_name for file_name in files if file_name.lower().endswith(".gguf")
        ]
        if len(gguf_files) == 1:
            return gguf_files[0]

        raise RuntimeError(
            "Could not identify one Q4_K_M GGUF file. "
            f"Set GGUF_FILENAME explicitly; files found: {gguf_files}"
        )

    def statuses(self) -> list[dict[str, Any]]:
        return [status.as_dict() for status in self._statuses.values()]

    def get_status(self, key: str) -> ModelStatus:
        return self._statuses[key]

    def is_loaded(self, key: str) -> bool:
        return self._statuses[key].status == "loaded"

    def compare(
        self,
        question: str,
        max_new_tokens: int,
        temperature: float,
        seed: int | None,
    ) -> list[dict[str, Any]]:
        results = []
        for key in ("base", "lora", "gguf"):
            status = self._statuses[key]
            started = time.perf_counter()
            result: dict[str, Any] = {
                "key": key,
                "label": status.label,
                "model_id": status.model_id,
                "status": "error",
                "answer": None,
                "latency_ms": None,
                "error": None,
            }
            if not self.is_loaded(key):
                result["error"] = status.error or "Model is not available."
                results.append(result)
                continue
            try:
                result["answer"] = self.generate(
                    key,
                    question,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    seed=seed,
                )
                result["status"] = "ok"
                result["latency_ms"] = round(
                    (time.perf_counter() - started) * 1000, 1
                )
            except Exception as exc:
                result["error"] = self._format_error(exc)
            results.append(result)
        return results

    def generate(
        self,
        key: str,
        question: str,
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int | None,
    ) -> str:
        if not self.is_loaded(key):
            raise RuntimeError(self._statuses[key].error or f"{key} is unavailable")
        # llama.cpp and generation on a shared torch module should not be
        # entered concurrently by multiple request threads.
        with self._inference_lock:
            if key == "gguf":
                return self._generate_gguf(
                    question,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    seed=seed,
                )
            return self._generate_transformers(
                key,
                question,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                seed=seed,
            )

    def _generate_transformers(
        self,
        key: str,
        question: str,
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int | None,
    ) -> str:
        import torch

        if seed is not None:
            torch.manual_seed(seed)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        try:
            input_ids = self._tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                enable_thinking=False,
            )
        except TypeError:
            # Older Transformers releases do not expose enable_thinking yet.
            input_ids = self._tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        input_ids = input_ids.to("cpu")
        model = self._lora_model if key == "lora" else self._base_model
        adapter_context = (
            nullcontext()
            if key == "lora" or self._lora_model is None
            else self._lora_model.disable_adapter()
        )
        generation_kwargs = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            generation_kwargs.update({"temperature": temperature, "top_p": 0.95})

        with torch.inference_mode(), adapter_context:
            output_ids = model.generate(**generation_kwargs)
        new_tokens = output_ids[0, input_ids.shape[-1] :]
        return self._clean_answer(self._tokenizer.decode(new_tokens, skip_special_tokens=True))

    def _generate_gguf(
        self,
        question: str,
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int | None,
    ) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        response = self._gguf_model.create_chat_completion(
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
            top_p=0.95,
        )
        return self._clean_answer(response["choices"][0]["message"]["content"])

    @staticmethod
    def _clean_answer(answer: str) -> str:
        answer = answer.replace("<|im_end|>", "").strip()
        if "</think>" in answer:
            answer = answer.split("</think>", 1)[1].strip()
        return answer or "The model returned an empty answer."

    @staticmethod
    def _format_error(exc: Exception) -> str:
        message = str(exc).strip() or exc.__class__.__name__
        if "404" in message or "not found" in message.lower():
            return f"Hugging Face repository or file not found: {message}"
        return f"{exc.__class__.__name__}: {message}"
