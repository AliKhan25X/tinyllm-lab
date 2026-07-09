"""TinyLLM Lab: code-first LLM internals in pure Python."""

from tinyllm_lab.attention import MultiHeadSelfAttention, causal_mask, scaled_dot_product_attention
from tinyllm_lab.evaluation import contains_match, exact_match, mean_reciprocal_rank, recall_at_k
from tinyllm_lab.retrieval import HashingVectorizer, VectorIndex
from tinyllm_lab.sampling import sample_next
from tinyllm_lab.tokenizer import BPETokenizer

__all__ = [
    "BPETokenizer",
    "HashingVectorizer",
    "MultiHeadSelfAttention",
    "VectorIndex",
    "causal_mask",
    "contains_match",
    "exact_match",
    "mean_reciprocal_rank",
    "recall_at_k",
    "sample_next",
    "scaled_dot_product_attention",
]
