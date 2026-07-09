from __future__ import annotations

import json
import math
from pathlib import Path
import re

from tinyllm_lab.retrieval import VectorIndex


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def exact_match(prediction: str, expected: str) -> bool:
    return normalize_text(prediction) == normalize_text(expected)


def contains_match(prediction: str, expected: str) -> bool:
    normalized_prediction = normalize_text(prediction)
    normalized_expected = normalize_text(expected)
    return normalized_expected in normalized_prediction


def recall_at_k(ranked_ids: list[int], relevant_ids: set[int], k: int) -> float:
    if not relevant_ids:
        return 0.0
    found = set(ranked_ids[:k]) & relevant_ids
    return len(found) / len(relevant_ids)


def mean_reciprocal_rank(ranked_ids: list[int], relevant_ids: set[int]) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1 / rank
    return 0.0


def cross_entropy(probabilities: list[float]) -> float:
    if not probabilities:
        raise ValueError("probabilities cannot be empty")
    return -sum(math.log(max(probability, 1e-12)) for probability in probabilities) / len(probabilities)


def perplexity(probabilities: list[float]) -> float:
    return math.exp(cross_entropy(probabilities))


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def evaluate_retriever(index: VectorIndex, questions: list[dict], top_k: int = 3) -> dict[str, float]:
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []

    for question in questions:
        relevant_ids = set(question.get("relevant_doc_ids", []))
        results = index.search(question["query"], top_k=top_k)
        ranked_ids = [int(result["doc_id"]) for result in results]
        recalls.append(recall_at_k(ranked_ids, relevant_ids, top_k))
        reciprocal_ranks.append(mean_reciprocal_rank(ranked_ids, relevant_ids))

    count = len(questions) or 1
    return {
        f"recall@{top_k}": sum(recalls) / count,
        "mrr": sum(reciprocal_ranks) / count,
        "questions": float(len(questions)),
    }
