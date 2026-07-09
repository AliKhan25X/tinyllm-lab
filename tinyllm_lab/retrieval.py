from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import re
from pathlib import Path


TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


@dataclass
class HashingVectorizer:
    dimensions: int = 128
    ngram_range: tuple[int, int] = (1, 2)

    def embed(self, text: str) -> list[float]:
        vector = [0.0 for _ in range(self.dimensions)]
        terms = _tokens(text)
        for ngram_size in range(self.ngram_range[0], self.ngram_range[1] + 1):
            for index in range(0, max(0, len(terms) - ngram_size + 1)):
                ngram = " ".join(terms[index : index + ngram_size])
                bucket, sign = self._hash(ngram)
                vector[bucket] += sign
        return self._normalize(vector)

    def _hash(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(digest, byteorder="big", signed=False)
        return number % self.dimensions, 1.0 if number % 2 == 0 else -1.0

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


@dataclass
class VectorIndex:
    vectorizer: HashingVectorizer = field(default_factory=HashingVectorizer)
    documents: list[str] = field(default_factory=list)
    vectors: list[list[float]] = field(default_factory=list)

    def add(self, document: str) -> None:
        self.documents.append(document)
        self.vectors.append(self.vectorizer.embed(document))

    def add_many(self, documents: list[str] | tuple[str, ...]) -> None:
        for document in documents:
            if document.strip():
                self.add(document.strip())

    def search(self, query: str, top_k: int = 3) -> list[dict[str, float | int | str]]:
        query_vector = self.vectorizer.embed(query)
        scored = [
            {
                "rank": 0,
                "doc_id": doc_id,
                "score": cosine(query_vector, vector),
                "text": self.documents[doc_id],
            }
            for doc_id, vector in enumerate(self.vectors)
        ]
        scored.sort(key=lambda item: item["score"], reverse=True)
        for rank, item in enumerate(scored[:top_k], start=1):
            item["rank"] = rank
        return scored[:top_k]

    def save(self, path: str | Path) -> None:
        payload = {
            "dimensions": self.vectorizer.dimensions,
            "ngram_range": self.vectorizer.ngram_range,
            "documents": self.documents,
            "vectors": self.vectors,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "VectorIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        index = cls(
            vectorizer=HashingVectorizer(
                dimensions=int(payload["dimensions"]),
                ngram_range=tuple(payload["ngram_range"]),
            )
        )
        index.documents = list(payload["documents"])
        index.vectors = [list(map(float, vector)) for vector in payload["vectors"]]
        return index
