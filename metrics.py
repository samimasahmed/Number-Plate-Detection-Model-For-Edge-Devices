"""Benchmark scoring helpers."""

import re
from typing import Iterable, Tuple


NORMALIZE_RE = re.compile(r"[^A-Z0-9]")


def normalize_plate(text: str) -> str:
    return NORMALIZE_RE.sub("", (text or "").upper())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (ca != cb)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def exact_accuracy(pairs: Iterable[Tuple[str, str]]) -> float:
    items = list(pairs)
    if not items:
        return None
    correct = sum(1 for pred, truth in items if pred == truth)
    return correct / len(items)


def character_accuracy(pairs: Iterable[Tuple[str, str]]) -> float:
    items = list(pairs)
    if not items:
        return None

    total_chars = 0
    total_errors = 0
    for pred, truth in items:
        total_chars += max(len(truth), 1)
        total_errors += levenshtein(pred, truth)

    return max(0.0, 1.0 - (total_errors / total_chars))
