from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import re
from pathlib import Path


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
END_WORD = "</w>"


def _words(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


@dataclass
class BPETokenizer:
    """A compact BPE-style tokenizer implemented from scratch.

    The tokenizer starts with characters and repeatedly merges frequent adjacent
    token pairs. It is intentionally small, deterministic, and easy to inspect.
    """

    vocab: dict[str, int] = field(default_factory=dict)
    merges: list[tuple[str, str]] = field(default_factory=list)
    special_tokens: tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>")

    def train(
        self,
        texts: list[str] | tuple[str, ...],
        vocab_size: int = 200,
        min_pair_freq: int = 2,
    ) -> "BPETokenizer":
        if vocab_size < len(self.special_tokens) + 10:
            raise ValueError("vocab_size is too small for useful BPE training")

        corpus = Counter()
        base_symbols = {END_WORD}
        for text in texts:
            for word in _words(text):
                pieces = list(word) + [END_WORD]
                base_symbols.update(pieces)
                corpus[tuple(pieces)] += 1

        self.merges = []
        while True:
            pairs = Counter()
            for tokens, freq in corpus.items():
                for left, right in zip(tokens, tokens[1:]):
                    pairs[(left, right)] += freq

            if not pairs:
                break

            best_pair, best_freq = pairs.most_common(1)[0]
            if best_freq < min_pair_freq:
                break

            current_symbols = {symbol for tokens in corpus for symbol in tokens}
            if len(current_symbols) + len(self.special_tokens) >= vocab_size:
                break

            self.merges.append(best_pair)
            corpus = self._merge_corpus(corpus, best_pair)

        symbols = set()
        for tokens in corpus:
            symbols.update(tokens)

        merge_symbols = {left + right for left, right in self.merges}
        ordered = list(self.special_tokens)
        for token in sorted(base_symbols) + sorted(merge_symbols) + sorted(symbols):
            if token not in ordered:
                ordered.append(token)
        self.vocab = {token: idx for idx, token in enumerate(ordered[:vocab_size])}
        return self

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self._ensure_ready()
        ids: list[int] = []
        if add_special_tokens:
            ids.append(self.vocab["<bos>"])
        for word in _words(text):
            for token in self.encode_word(word):
                ids.append(self.vocab.get(token, self.vocab["<unk>"]))
        if add_special_tokens:
            ids.append(self.vocab["<eos>"])
        return ids

    def encode_word(self, word: str) -> list[str]:
        tokens = list(word.lower()) + [END_WORD]
        for pair in self.merges:
            tokens = self._merge_tokens(tokens, pair)
        return tokens

    def decode(self, token_ids: list[int] | tuple[int, ...]) -> str:
        self._ensure_ready()
        inverse_vocab = {idx: token for token, idx in self.vocab.items()}
        parts: list[str] = []
        current = ""
        for token_id in token_ids:
            token = inverse_vocab.get(token_id, "<unk>")
            if token in self.special_tokens:
                continue
            if token.endswith(END_WORD):
                current += token.removesuffix(END_WORD)
                if current:
                    parts.append(current)
                current = ""
            else:
                current += token
        if current:
            parts.append(current)
        return " ".join(parts)

    def tokens(self, token_ids: list[int] | tuple[int, ...]) -> list[str]:
        self._ensure_ready()
        inverse_vocab = {idx: token for token, idx in self.vocab.items()}
        return [inverse_vocab.get(token_id, "<unk>") for token_id in token_ids]

    def save(self, path: str | Path) -> None:
        self._ensure_ready()
        payload = {
            "vocab": self.vocab,
            "merges": self.merges,
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            vocab={token: int(idx) for token, idx in payload["vocab"].items()},
            merges=[tuple(pair) for pair in payload["merges"]],
            special_tokens=tuple(payload["special_tokens"]),
        )

    def _ensure_ready(self) -> None:
        if not self.vocab:
            raise ValueError("Tokenizer is not trained or loaded")

    @staticmethod
    def _merge_tokens(tokens: list[str], pair: tuple[str, str]) -> list[str]:
        merged: list[str] = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
                merged.append(tokens[i] + tokens[i + 1])
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        return merged

    @classmethod
    def _merge_corpus(
        cls,
        corpus: Counter[tuple[str, ...]],
        pair: tuple[str, str],
    ) -> Counter[tuple[str, ...]]:
        merged = Counter()
        for tokens, freq in corpus.items():
            merged[tuple(cls._merge_tokens(list(tokens), pair))] += freq
        return merged
