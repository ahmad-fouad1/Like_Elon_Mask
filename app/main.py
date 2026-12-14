"""FastAPI service for comparing the three Talk Like Elon models."""

from __future__ import annotations

from contextlib import asynccontextmanager
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from .config import ALLOWED_ORIGINS, BASE_MODEL_ID, HF_REPO_ID
from .model_service import ModelManager


manager = ModelManager()


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=256, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    seed: int | None = Field(default=None)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class GenerateRequest(ChatRequest):
    model: Literal["base", "lora", "gguf"] = "gguf"


class ModelResult(BaseModel):
    key: str
    label: str
    model_id: str
    status: str
    answer: str | None = None
    latency_ms: float | None = None
    error: str | None = None


class CompareResponse(BaseModel):
    question: str
    results: list[ModelResult]


class ChatResponse(BaseModel):
    answer: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model: str
    base_model: str
    quantization: str
    models: list[dict[str, Any]]


@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(manager.load_all)
    yield


app = FastAPI(
    title="Talk Like Elon - Model Comparison API",
    description=(
        "Compare the un-fine-tuned Qwen3 base model, the LoRA adapter, and "
        "the Q4_K_M GGUF export on the same question."
    ),
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if "*" in ALLOWED_ORIGINS else ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["meta"])
async def root() -> dict[str, str]:
    return {
        "service": "Talk Like Elon model comparison",
        "docs": "/docs",
        "health": "/health",
        "generate": "/generate",
        "compare": "/compare",
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    statuses = manager.statuses()
    is_healthy = all(item["status"] == "loaded" for item in statuses)
    return HealthResponse(
        status="ok" if is_healthy else "degraded",
        model=HF_REPO_ID,
        base_model=BASE_MODEL_ID,
        quantization="Q4_K_M",
        models=statuses,
    )


@app.post("/chat", response_model=ChatResponse, tags=["inference"])
async def chat(payload: ChatRequest) -> ChatResponse:
    """Assignment-compatible endpoint backed by the Q4_K_M model."""

    if not manager.is_loaded("gguf"):
        raise HTTPException(
            status_code=503,
            detail=manager.get_status("gguf").error or "GGUF model is unavailable",
        )
    started = time.perf_counter()
    try:
        answer = await run_in_threadpool(
            manager.generate,
            "gguf",
            payload.question,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
            seed=payload.seed,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ChatResponse(
        answer=answer,
        latency_ms=round((time.perf_counter() - started) * 1000, 1),
    )


@app.post("/generate", response_model=ModelResult, tags=["inference"])
async def generate(payload: GenerateRequest) -> ModelResult:
    """Run exactly one user-selected model."""

    selected = manager.get_status(payload.model)
    if not manager.is_loaded(payload.model):
        raise HTTPException(
            status_code=503,
            detail=selected.error or f"{payload.model} model is unavailable",
        )

    started = time.perf_counter()
    try:
        answer = await run_in_threadpool(
            manager.generate,
            payload.model,
            payload.question,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
            seed=payload.seed,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ModelResult(
        key=payload.model,
        label=selected.label,
        model_id=selected.model_id,
        status="ok",
        answer=answer,
        latency_ms=round((time.perf_counter() - started) * 1000, 1),
    )


@app.post("/compare", response_model=CompareResponse, tags=["inference"])
async def compare(payload: ChatRequest) -> CompareResponse:
    results = await run_in_threadpool(
        manager.compare,
        payload.question,
        payload.max_new_tokens,
        payload.temperature,
        payload.seed,
    )
    return CompareResponse(question=payload.question, results=results)
