from __future__ import annotations

from dataclasses import dataclass
import math
import random

from tinyllm_lab.attention import Matrix, MultiHeadSelfAttention, Vector, matmul


def layer_norm(row: Vector, eps: float = 1e-5) -> Vector:
    mean = sum(row) / len(row)
    variance = sum((value - mean) ** 2 for value in row) / len(row)
    scale = math.sqrt(variance + eps)
    return [(value - mean) / scale for value in row]


def gelu(value: float) -> float:
    return 0.5 * value * (1 + math.tanh(math.sqrt(2 / math.pi) * (value + 0.044715 * value**3)))


def add(left: Matrix, right: Matrix) -> Matrix:
    return [[a + b for a, b in zip(left_row, right_row)] for left_row, right_row in zip(left, right)]


def normalize(inputs: Matrix) -> Matrix:
    return [layer_norm(row) for row in inputs]


def _random_matrix(rows: int, cols: int, rng: random.Random) -> Matrix:
    limit = math.sqrt(6 / (rows + cols))
    return [[rng.uniform(-limit, limit) for _ in range(cols)] for _ in range(rows)]


@dataclass
class TinyTransformerBlock:
    """A minimal transformer block: attention, residuals, layer norm, and MLP."""

    embed_dim: int
    num_heads: int = 2
    mlp_ratio: int = 4
    seed: int = 11

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        hidden_dim = self.embed_dim * self.mlp_ratio
        self.attention = MultiHeadSelfAttention(self.embed_dim, self.num_heads, self.seed)
        self.w1 = _random_matrix(self.embed_dim, hidden_dim, rng)
        self.w2 = _random_matrix(hidden_dim, self.embed_dim, rng)

    def forward(self, inputs: Matrix) -> Matrix:
        attention_output, _ = self.attention.forward(normalize(inputs), use_causal_mask=True)
        with_attention = add(inputs, attention_output)
        hidden = matmul(normalize(with_attention), self.w1)
        activated = [[gelu(value) for value in row] for row in hidden]
        mlp_output = matmul(activated, self.w2)
        return add(with_attention, mlp_output)
