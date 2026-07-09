from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinyllm_lab.attention import MultiHeadSelfAttention
from tinyllm_lab.evaluation import evaluate_retriever, load_jsonl
from tinyllm_lab.retrieval import VectorIndex
from tinyllm_lab.sampling import build_bigram_model, generate_text
from tinyllm_lab.tokenizer import BPETokenizer


def read_corpus(path: str | Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def cmd_tokenize(args: argparse.Namespace) -> None:
    if args.load:
        tokenizer = BPETokenizer.load(args.load)
    else:
        tokenizer = BPETokenizer().train(read_corpus(args.train_file), vocab_size=args.vocab_size)
    if args.save:
        tokenizer.save(args.save)

    ids = tokenizer.encode(args.text, add_special_tokens=args.special_tokens)
    print(json.dumps({"ids": ids, "tokens": tokenizer.tokens(ids), "decoded": tokenizer.decode(ids)}, indent=2))


def cmd_attention_demo(args: argparse.Namespace) -> None:
    tokens = args.tokens.split()
    embed_dim = args.embed_dim
    vectors = []
    for row, token in enumerate(tokens):
        vector = [0.0 for _ in range(embed_dim)]
        for col, byte in enumerate(token.encode("utf-8")):
            vector[col % embed_dim] += (byte % 31) / 31
        vector[row % embed_dim] += 1.0
        vectors.append(vector)

    attention = MultiHeadSelfAttention(embed_dim=embed_dim, num_heads=args.heads, seed=args.seed)
    output, weights = attention.forward(vectors, use_causal_mask=True)
    print(
        json.dumps(
            {
                "tokens": tokens,
                "output_shape": [len(output), len(output[0]) if output else 0],
                "first_head_attention": weights[0] if weights else [],
            },
            indent=2,
        )
    )


def cmd_retrieve(args: argparse.Namespace) -> None:
    index = VectorIndex()
    index.add_many(read_corpus(args.corpus))
    print(json.dumps(index.search(args.query, top_k=args.top_k), indent=2))


def cmd_sample(args: argparse.Namespace) -> None:
    corpus = Path(args.corpus).read_text(encoding="utf-8")
    model = build_bigram_model(corpus)
    print(
        generate_text(
            model,
            prompt=args.prompt,
            steps=args.steps,
            strategy=args.strategy,
            top_k=args.top_k,
            top_p=args.top_p,
            temperature=args.temperature,
            seed=args.seed,
        )
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    index = VectorIndex()
    index.add_many(read_corpus(args.corpus))
    questions = load_jsonl(args.questions)
    print(json.dumps(evaluate_retriever(index, questions, top_k=args.top_k), indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TinyLLM Lab: pure-code LLM internals")
    subparsers = parser.add_subparsers(dest="command", required=True)

    tokenize = subparsers.add_parser("tokenize", help="Train/load a BPE tokenizer and encode text")
    tokenize.add_argument("--train-file", default="examples/corpus.txt")
    tokenize.add_argument("--load")
    tokenize.add_argument("--save")
    tokenize.add_argument("--text", required=True)
    tokenize.add_argument("--vocab-size", type=int, default=160)
    tokenize.add_argument("--special-tokens", action="store_true")
    tokenize.set_defaults(func=cmd_tokenize)

    attention = subparsers.add_parser("attention-demo", help="Run a tiny multi-head attention forward pass")
    attention.add_argument("--tokens", required=True)
    attention.add_argument("--embed-dim", type=int, default=8)
    attention.add_argument("--heads", type=int, default=2)
    attention.add_argument("--seed", type=int, default=7)
    attention.set_defaults(func=cmd_attention_demo)

    retrieve = subparsers.add_parser("retrieve", help="Search a corpus with hashing-vector retrieval")
    retrieve.add_argument("--corpus", default="examples/corpus.txt")
    retrieve.add_argument("--query", required=True)
    retrieve.add_argument("--top-k", type=int, default=3)
    retrieve.set_defaults(func=cmd_retrieve)

    sample = subparsers.add_parser("sample", help="Generate text from a tiny bigram model")
    sample.add_argument("--corpus", default="examples/corpus.txt")
    sample.add_argument("--prompt", required=True)
    sample.add_argument("--steps", type=int, default=20)
    sample.add_argument("--strategy", choices=["greedy", "top-k", "top-p", "temperature"], default="top-p")
    sample.add_argument("--top-k", type=int, default=5)
    sample.add_argument("--top-p", type=float, default=0.9)
    sample.add_argument("--temperature", type=float, default=1.0)
    sample.add_argument("--seed", type=int, default=13)
    sample.set_defaults(func=cmd_sample)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate retrieval against JSONL questions")
    evaluate.add_argument("--corpus", default="examples/corpus.txt")
    evaluate.add_argument("--questions", default="examples/questions.jsonl")
    evaluate.add_argument("--top-k", type=int, default=3)
    evaluate.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
