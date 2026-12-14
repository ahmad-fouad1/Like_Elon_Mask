"""Run a deterministic held-out comparison against a running local API.

Usage:
    python scripts/evaluate.py --api http://localhost:8000 --limit 12

The split is by interview_group_id so questions from the same interview do
not leak between the training/evaluation views. Results are written outside
the source dataset under evaluation/results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def held_out_records(records: list[dict], fraction: float = 0.2) -> list[dict]:
    groups = sorted({record["interview_group_id"] for record in records})
    split_at = max(1, int(len(groups) * (1 - fraction)))
    held_out_groups = set(groups[split_at:])
    return [record for record in records if record["interview_group_id"] in held_out_groups]


def post_json(url: str, payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="evaluation/results.json")
    args = parser.parse_args()

    dataset_path = ROOT / "data" / "elon_qa.json"
    records = json.loads(dataset_path.read_text(encoding="utf-8"))
    records = held_out_records(records)[: args.limit]
    rows = []
    for index, record in enumerate(records, start=1):
        print(f"[{index}/{len(records)}] {record['question'][:80]}")
        payload = {
            "question": record["question"],
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "seed": args.seed,
        }
        try:
            comparison = post_json(f"{args.api.rstrip('/')}/compare", payload)
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"API request failed: {exc}", file=sys.stderr)
            return 1
        rows.append(
            {
                "interview_group_id": record["interview_group_id"],
                "question": record["question"],
                "reference_answer": record["answer"],
                "results": comparison.get("results", []),
            }
        )

    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} comparisons to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
