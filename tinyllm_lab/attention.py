from __future__ import annotations

from dataclasses import dataclass
import math
import random


Vector = list[float]
Matrix = list[Vector]


def dot(left: Vector, right: Vector) -> float:
    return sum(a * b for a, b in zip(left, right))


def softmax(values: Vector) -> Vector:
    if not values:
        return []
    max_value = max(values)
    exps = [math.exp(value - max_value) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def causal_mask(size: int) -> list[list[bool]]:
    return [[col <= row for col in range(size)] for row in range(size)]


def scaled_dot_product_attention(
    queries: Matrix,
    keys: Matrix,
    values: Matrix,
    mask: list[list[bool]] | None = None,
) -> tuple[Matrix, Matrix]:
    if not queries or not keys or not values:
        return [], []
    if len(keys) != len(values):
        raise ValueError("keys and values must have the same sequence length")
    if len(queries[0]) != len(keys[0]):
        raise ValueError("query and key dimensions must match")

    scale = math.sqrt(len(keys[0]))
    outputs: Matrix = []
    attention_weights: Matrix = []

    for row_idx, query in enumerate(queries):
        scores = [dot(query, key) / scale for key in keys]
        if mask is not None:
            scores = [
                score if mask[row_idx][col_idx] else float("-inf")
                for col_idx, score in enumerate(scores)
            ]
        weights = softmax(scores)
        output = [
            sum(weight * value[col] for weight, value in zip(weights, values))
            for col in range(len(values[0]))
        ]
        outputs.append(output)
        attention_weights.append(weights)

    return outputs, attention_weights


def matmul(inputs: Matrix, weights: Matrix) -> Matrix:
    output_width = len(weights[0])
    return [
        [
            sum(row[in_col] * weights[in_col][out_col] for in_col in range(len(row)))
            for out_col in range(output_width)
        ]
        for row in inputs
    ]


def split_heads(inputs: Matrix, num_heads: int) -> list[Matrix]:
    if len(inputs[0]) % num_heads != 0:
        raise ValueError("embedding dimension must be divisible by num_heads")
    head_dim = len(inputs[0]) // num_heads
    return [
        [row[head * head_dim : (head + 1) * head_dim] for row in inputs]
        for head in range(num_heads)
    ]


def concat_heads(heads: list[Matrix]) -> Matrix:
    sequence_length = len(heads[0])
    return [
        [value for head in heads for value in head[row_idx]]
        for row_idx in range(sequence_length)
    ]


def _random_matrix(rows: int, cols: int, rng: random.Random) -> Matrix:
    limit = math.sqrt(6 / (rows + cols))
    return [[rng.uniform(-limit, limit) for _ in range(cols)] for _ in range(rows)]


@dataclass
class MultiHeadSelfAttention:
    embed_dim: int
    num_heads: int = 2
    seed: int = 7

    def __post_init__(self) -> None:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        rng = random.Random(self.seed)
        self.w_q = _random_matrix(self.embed_dim, self.embed_dim, rng)
        self.w_k = _random_matrix(self.embed_dim, self.embed_dim, rng)
        self.w_v = _random_matrix(self.embed_dim, self.embed_dim, rng)
        self.w_o = _random_matrix(self.embed_dim, self.embed_dim, rng)

    def forward(self, inputs: Matrix, use_causal_mask: bool = True) -> tuple[Matrix, list[Matrix]]:
        queries = matmul(inputs, self.w_q)
        keys = matmul(inputs, self.w_k)
        values = matmul(inputs, self.w_v)

        q_heads = split_heads(queries, self.num_heads)
        k_heads = split_heads(keys, self.num_heads)
        v_heads = split_heads(values, self.num_heads)

        mask = causal_mask(len(inputs)) if use_causal_mask else None
        head_outputs: list[Matrix] = []
        all_weights: list[Matrix] = []

        for q_head, k_head, v_head in zip(q_heads, k_heads, v_heads):
            output, weights = scaled_dot_product_attention(q_head, k_head, v_head, mask)
            head_outputs.append(output)
            all_weights.append(weights)

        return matmul(concat_heads(head_outputs), self.w_o), all_weights
