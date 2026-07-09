from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
import re


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def normalize_logits(logits: dict[str, float], temperature: float = 1.0) -> list[tuple[str, float]]:
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0")
    if not logits:
        raise ValueError("logits cannot be empty")

    max_logit = max(logits.values())
    weighted = {
        token: math.exp((score - max_logit) / temperature)
        for token, score in logits.items()
    }
    total = sum(weighted.values())
    return sorted(
        [(token, score / total) for token, score in weighted.items()],
        key=lambda item: item[1],
        reverse=True,
    )


def sample_next(
    logits: dict[str, float],
    strategy: str = "top-p",
    top_k: int = 5,
    top_p: float = 0.9,
    temperature: float = 1.0,
    seed: int | None = None,
) -> str:
    distribution = normalize_logits(logits, temperature)

    if strategy == "greedy":
        return distribution[0][0]
    if strategy == "top-k":
        candidates = distribution[: max(1, top_k)]
    elif strategy == "top-p":
        candidates = []
        cumulative = 0.0
        for token, probability in distribution:
            candidates.append((token, probability))
            cumulative += probability
            if cumulative >= top_p:
                break
    elif strategy == "temperature":
        candidates = distribution
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")

    return _weighted_choice(candidates, random.Random(seed))


def build_bigram_model(text: str) -> dict[str, Counter[str]]:
    tokens = ["<bos>"] + TOKEN_PATTERN.findall(text.lower()) + ["<eos>"]
    transitions: dict[str, Counter[str]] = defaultdict(Counter)
    for previous, current in zip(tokens, tokens[1:]):
        transitions[previous][current] += 1
    return transitions


def generate_text(
    model: dict[str, Counter[str]],
    prompt: str,
    steps: int = 20,
    strategy: str = "top-p",
    top_k: int = 5,
    top_p: float = 0.9,
    temperature: float = 1.0,
    seed: int = 13,
) -> str:
    rng = random.Random(seed)
    generated = TOKEN_PATTERN.findall(prompt.lower())
    current = generated[-1] if generated else "<bos>"

    for _ in range(steps):
        counts = model.get(current) or model.get("<bos>")
        if not counts:
            break
        logits = {token: math.log(count + 1) for token, count in counts.items()}
        next_token = sample_next(
            logits,
            strategy=strategy,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            seed=rng.randint(0, 1_000_000),
        )
        if next_token == "<eos>":
            break
        generated.append(next_token)
        current = next_token

    return _detokenize(generated)


def _weighted_choice(candidates: list[tuple[str, float]], rng: random.Random) -> str:
    total = sum(probability for _, probability in candidates)
    threshold = rng.random() * total
    cumulative = 0.0
    for token, probability in candidates:
        cumulative += probability
        if cumulative >= threshold:
            return token
    return candidates[-1][0]


def _detokenize(tokens: list[str]) -> str:
    text = " ".join(tokens)
    return (
        text.replace(" .", ".")
        .replace(" ,", ",")
        .replace(" !", "!")
        .replace(" ?", "?")
        .replace(" :", ":")
        .replace(" ;", ";")
    )
