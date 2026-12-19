"""Collect and score a deterministic held-out comparison.

This script deliberately does not load models itself. It calls the running
comparison API, so the exact same request is evaluated by the base, LoRA, and
GGUF backends. Collection and scoring are separate phases so predictions can
be inspected or re-scored without contacting the API again.

Examples (run these later, when the API is ready)::

    # Collect predictions and write a scored report for the official test set.
    python scripts/evaluate.py --mode all --api http://localhost:8000

    # Collect a small sample first.
    python scripts/evaluate.py --mode collect --limit 12

    # Score an existing prediction file without running inference.
    python scripts/evaluate.py --mode score \
        --predictions evaluation/predictions.json \
        --output evaluation/results.json

The default dataset is data/elon mask dataset/test.json. For the cleaned
elon_qa.json file, pass --group-holdout to hold out the last 20% of sorted
interview_group_id values.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data" / "elon mask dataset" / "test.json"
MODEL_KEYS = ("base", "lora", "gguf")
TOKEN_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)


def held_out_records(records: list[dict[str, Any]], fraction: float = 0.2) -> list[dict[str, Any]]:
    """Return records from a group-disjoint held-out suffix."""

    groups = sorted(
        {record["interview_group_id"] for record in records if record.get("interview_group_id")}
    )
    if not groups:
        raise ValueError("--group-holdout requires interview_group_id fields")
    split_at = max(1, math.floor(len(groups) * (1 - fraction)))
    held_out_groups = set(groups[split_at:])
    return [record for record in records if record.get("interview_group_id") in held_out_groups]


def load_records(dataset_path: Path, group_holdout: bool) -> list[dict[str, Any]]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list in {dataset_path}")

    records: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Record {index} in {dataset_path} is not an object")

        if "question" in item and "answer" in item:
            question = str(item["question"]).strip()
            reference = str(item["answer"]).strip()
        else:
            messages = item.get("messages")
            if not isinstance(messages, list):
                raise ValueError(
                    f"Record {index} must contain question/answer or messages"
                )
            user_messages = [m for m in messages if m.get("role") == "user"]
            assistant_messages = [m for m in messages if m.get("role") == "assistant"]
            if not user_messages or not assistant_messages:
                raise ValueError(f"Record {index} is missing user or assistant content")
            question = str(user_messages[-1]["content"]).strip()
            reference = str(assistant_messages[-1]["content"]).strip()

        if not question or not reference:
            raise ValueError(f"Record {index} has an empty question or reference answer")
        records.append(
            {
                "record_id": item.get("id", index),
                "interview_group_id": item.get("interview_group_id"),
                "question": question,
                "reference_answer": reference,
            }
        )

    if group_holdout:
        records = held_out_records(records)
    return records


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    if not isinstance(result, dict):
        raise ValueError("API response was not a JSON object")
    return result


def collect_predictions(
    records: list[dict[str, Any]],
    *,
    model_keys: tuple[str, ...],
    api: str,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    timeout: float,
    continue_on_error: bool,
) -> list[dict[str, Any]]:
    """Call /generate for selected models and preserve raw responses."""

    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        print(f"[{index}/{len(records)}] {record['question'][:80]}")
        payload = {
            "question": record["question"],
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "seed": seed,
        }
        started = time.perf_counter()
        row = dict(record)
        try:
            results = []
            for model_key in model_keys:
                model_payload = {**payload, "model": model_key}
                result = post_json(
                    f"{api.rstrip('/')}/generate", model_payload, timeout=timeout
                )
                results.append(result)
            row["results"] = results
            row["request_latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            row["results"] = []
            row["request_error"] = f"{exc.__class__.__name__}: {exc}"
            if not continue_on_error:
                raise RuntimeError(
                    f"API request failed at record {index}: {exc}"
                ) from exc
            print(f"  request failed: {exc}", file=sys.stderr)
        rows.append(row)
    return rows


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


def token_f1(reference: list[str], prediction: list[str]) -> dict[str, float]:
    ref_counts = Counter(reference)
    pred_counts = Counter(prediction)
    overlap = sum((ref_counts & pred_counts).values())
    precision = overlap / len(prediction) if prediction else 0.0
    recall = overlap / len(reference) if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_l_f1(reference: list[str], prediction: list[str]) -> float:
    """Compute ROUGE-L F1 using a small, dependency-free LCS implementation."""

    if not reference or not prediction:
        return 0.0
    previous = [0] * (len(prediction) + 1)
    for ref_token in reference:
        current = [0]
        for index, pred_token in enumerate(prediction, start=1):
            if ref_token == pred_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    lcs = previous[-1]
    precision = lcs / len(prediction)
    recall = lcs / len(reference)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[round(quantile * 100) - 1]


def result_for(row: dict[str, Any], model_key: str) -> dict[str, Any] | None:
    return next(
        (item for item in row.get("results", []) if item.get("key") == model_key),
        None,
    )


def compute_bert_scores(
    rows: list[dict[str, Any]], model_key: str, model_type: str
) -> tuple[dict[int, float], str | None]:
    """Compute BERTScore F1 for successful rows, if the optional package works."""

    pairs: list[tuple[int, str, str]] = []
    for index, row in enumerate(rows):
        result = result_for(row, model_key)
        if result and result.get("status") == "ok" and result.get("answer"):
            pairs.append((index, str(result["answer"]), row["reference_answer"]))
    if not pairs:
        return {}, None

    try:
        from bert_score import score as bert_score

        _, _, f1 = bert_score(
            [prediction for _, prediction, _ in pairs],
            [reference for _, _, reference in pairs],
            model_type=model_type,
            lang="en",
            rescale_with_baseline=True,
            verbose=False,
        )
    except ImportError:
        return {}, "BERTScore unavailable: install the bert-score dependency."
    except Exception as exc:
        return {}, f"BERTScore unavailable: {exc.__class__.__name__}: {exc}"
    return {index: float(value) for (index, _, _), value in zip(pairs, f1)}, None


def score_model(
    rows: list[dict[str, Any]],
    model_key: str,
    bert_scores: dict[int, float] | None = None,
) -> dict[str, Any]:
    evaluated = 0
    successful = 0
    exact_matches = 0
    precision_scores: list[float] = []
    recall_scores: list[float] = []
    rouge_scores: list[float] = []
    bert_score_values: list[float] = []
    latencies: list[float] = []
    answer_lengths: list[int] = []
    test_losses: list[float] = []
    perplexities: list[float] = []
    memory_values: list[float] = []
    ttft_values: list[float] = []
    throughput_values: list[float] = []
    tps_values: list[float] = []
    errors: Counter[str] = Counter()

    for index, row in enumerate(rows):
        evaluated += 1
        result = result_for(row, model_key)
        if not result or result.get("status") != "ok" or not result.get("answer"):
            error = (result or {}).get("error") or row.get("request_error") or "missing result"
            errors[str(error)] += 1
            continue

        successful += 1
        reference_tokens = tokens(row["reference_answer"])
        prediction_tokens = tokens(str(result["answer"]))
        token_metrics = token_f1(reference_tokens, prediction_tokens)
        precision_scores.append(token_metrics["precision"])
        recall_scores.append(token_metrics["recall"])
        rouge_scores.append(rouge_l_f1(reference_tokens, prediction_tokens))
        exact_matches += int(reference_tokens == prediction_tokens)
        answer_lengths.append(len(prediction_tokens))
        if bert_scores and index in bert_scores:
            bert_score_values.append(bert_scores[index])
        if isinstance(result.get("latency_ms"), (int, float)):
            latencies.append(float(result["latency_ms"]))
        for values, key in (
            (test_losses, "test_loss"),
            (perplexities, "perplexity"),
            (memory_values, "memory_consumption_mb"),
            (ttft_values, "ttft_ms"),
            (throughput_values, "throughput_tps"),
        ):
            if isinstance(result.get(key), (int, float)):
                values.append(float(result[key]))
        if isinstance(result.get("tokens_per_second"), (int, float)):
            tps_values.append(float(result["tokens_per_second"]))
        elif isinstance(result.get("latency_ms"), (int, float)) and result["latency_ms"] > 0:
            # This is a transparent word-token approximation until the API
            # reports tokenizer-level generated token counts.
            tps_values.append(len(prediction_tokens) / (float(result["latency_ms"]) / 1000))

    def mean(values: list[float]) -> float | None:
        return round(statistics.mean(values), 4) if values else None

    rouge_mean = mean(rouge_scores)
    bert_mean = mean(bert_score_values)
    quality_values = [value for value in (rouge_mean, bert_mean) if value is not None]
    return {
        "evaluated": evaluated,
        "successful": successful,
        "failed": evaluated - successful,
        "success_rate": round(successful / evaluated, 4) if evaluated else 0.0,
        "exact_match": round(exact_matches / successful, 4) if successful else 0.0,
        "accuracy": round(exact_matches / successful, 4) if successful else 0.0,
        "rouge_l": rouge_mean,
        "bert_score_f1": bert_mean,
        "response_quality": mean(quality_values),
        "relevance": mean(precision_scores),
        "completeness": mean(recall_scores),
        "test_loss": mean(test_losses),
        "perplexity": mean(perplexities),
        "generation_speed_tps": mean(tps_values),
        "memory_consumption_mb": mean(memory_values),
        "latency_ms": mean(latencies),
        "ttft_ms": mean(ttft_values),
        "throughput_tps": mean(throughput_values),
        "answer_tokens_mean": mean([float(value) for value in answer_lengths]),
        "latency_ms_mean": mean(latencies),
        "latency_ms_p50": percentile(latencies, 0.50),
        "latency_ms_p95": percentile(latencies, 0.95),
        "errors": dict(errors),
    }


def score_predictions(
    rows: list[dict[str, Any]],
    *,
    model_keys: tuple[str, ...],
    dataset: str,
    group_holdout: bool,
    bert_model: str,
    skip_bert_score: bool,
) -> dict[str, Any]:
    bert_scores: dict[str, dict[int, float]] = {}
    bert_errors: dict[str, str] = {}
    if not skip_bert_score:
        for key in model_keys:
            values, error = compute_bert_scores(rows, key, bert_model)
            bert_scores[key] = values
            if error:
                bert_errors[key] = error

    models = {
        key: score_model(rows, key, bert_scores.get(key)) for key in model_keys
    }
    quantization_models = {}
    for name, key in (
        ("original_qwen3_1_7b", "base"),
        ("fine_tuned_fp16", "lora"),
        ("quantized_gguf_q4_k_m", "gguf"),
    ):
        if key in models:
            quantization_models[name] = {"model_key": key, **models[key]}
    return {
        "dataset": dataset,
        "group_holdout": group_holdout,
        "records": len(rows),
        "models_evaluated": list(model_keys),
        "metrics": [
            "test_loss",
            "perplexity",
            "rouge_l",
            "bert_score_f1",
            "exact_match",
            "accuracy",
            "response_quality",
            "relevance",
            "completeness",
            "generation_speed_tps",
            "memory_consumption_mb",
            "latency_ms",
            "ttft_ms",
            "throughput_tps",
        ],
        "accuracy_definition": "Normalized exact match against the reference answer.",
        "bert_score": {
            "model": bert_model,
            "errors": bert_errors,
        },
        "models": models,
        "quantization_evaluation": {
            "original_qwen3_1_7b": quantization_models["original_qwen3_1_7b"],
            "fine_tuned_fp16": quantization_models["fine_tuned_fp16"],
            "quantized_gguf_q4_k_m": quantization_models["quantized_gguf_q4_k_m"],
        },
        "predictions": rows,
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("collect", "score", "all"), default="all")
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--models",
        default=",".join(MODEL_KEYS),
        help="comma-separated models to evaluate: base,lora,gguf",
    )
    parser.add_argument("--group-holdout", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates every selected record")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--bert-model",
        default="microsoft/deberta-xlarge-mnli",
        help="Hugging Face model used by BERTScore",
    )
    parser.add_argument("--skip-bert-score", action="store_true")
    parser.add_argument("--predictions", default="evaluation/predictions.json")
    parser.add_argument("--output", default="evaluation/results.json")
    parser.add_argument(
        "--ui-output",
        default="ui/evaluation-results.json",
        help="copy the report into the static UI directory for the report page",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_keys = tuple(
        item.strip().lower() for item in args.models.split(",") if item.strip()
    )
    invalid_models = sorted(set(model_keys) - set(MODEL_KEYS))
    if not model_keys or invalid_models:
        raise SystemExit(
            "--models must contain one or more of: base,lora,gguf"
            + (f"; invalid: {', '.join(invalid_models)}" if invalid_models else "")
        )
    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = ROOT / dataset_path
    predictions_path = Path(args.predictions)
    if not predictions_path.is_absolute():
        predictions_path = ROOT / predictions_path
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    ui_output_path = Path(args.ui_output) if args.ui_output else None
    if ui_output_path is not None and not ui_output_path.is_absolute():
        ui_output_path = ROOT / ui_output_path

    if args.mode in ("collect", "all"):
        if predictions_path.exists() and not args.overwrite:
            raise SystemExit(
                f"Refusing to overwrite existing predictions: {predictions_path}. "
                "Use --overwrite or choose a different --predictions path."
            )
        records = load_records(dataset_path, args.group_holdout)
        if args.start_index < 0 or args.start_index >= len(records):
            raise SystemExit("--start-index must point inside the selected dataset")
        records = records[args.start_index :]
        if args.limit:
            if args.limit < 0:
                raise SystemExit("--limit must be >= 0")
            records = records[: args.limit]
        rows = collect_predictions(
            records,
            model_keys=model_keys,
            api=args.api,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
            timeout=args.timeout,
            continue_on_error=args.continue_on_error,
        )
        write_json(predictions_path, rows)
        print(f"Wrote {len(rows)} prediction rows to {predictions_path}")
    else:
        rows = json.loads(predictions_path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise SystemExit(f"Expected a JSON list in {predictions_path}")

    if args.mode in ("score", "all"):
        report = score_predictions(
            rows,
            model_keys=model_keys,
            dataset=str(dataset_path),
            group_holdout=args.group_holdout,
            bert_model=args.bert_model,
            skip_bert_score=args.skip_bert_score,
        )
        write_json(output_path, report)
        if ui_output_path is not None:
            write_json(ui_output_path, report)
            print(f"Copied report for the UI to {ui_output_path}")
        print(f"Wrote evaluation report to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
