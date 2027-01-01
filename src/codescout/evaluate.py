"""Measuring search quality without hand-labelled data.

A docstring describes, in a person's words, what a function does. So remove all
docstrings from the code, index it, search for each docstring's first sentence,
and see whether the function it came from is found.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from .chunks import chunk, words
from .index import Index, fuse


@dataclass(frozen=True)
class Question:
    text: str
    path: str
    name: str
    easy: bool  # the sentence has every word of the function's name


def questions(files: Mapping[str, str], sample: int, seed: int = 0) -> list[Question]:
    out = []
    for path, source in files.items():
        try:
            pieces = chunk(path, source)
        except (SyntaxError, ValueError, RecursionError):
            continue
        for c in pieces:
            first = " ".join(re.split(r"\n\s*\n|(?<=[a-z])\.\s", c.doc, maxsplit=1)[0].split())
            if c.kind == "function" and 5 <= len(first.split()) <= 40:
                short = set(words(c.name.rsplit(".", 1)[-1]))
                out.append(Question(first, path, c.name, short <= set(words(first))))
    # The same sentence on two functions has no single right answer.
    seen = Counter(q.text for q in out)
    out = [q for q in out if seen[q.text] == 1]
    return random.Random(seed).sample(out, min(sample, len(out)))


def evaluate(index: Index, asked: list[Question]) -> dict[str, dict[str, float]]:
    """Recall@1, @5 and @10, and mean reciprocal rank, for each search mode."""
    where = {
        (r[1], r[2], r[3]): r[0]
        for r in index.db.execute("SELECT id, path, name, first_line FROM chunks ORDER BY first_line DESC")
    }
    ids: dict[tuple[str, str], set[int]] = {}
    for (path, name, _), i in where.items():
        ids.setdefault((path, name), set()).add(i)
    lists = [
        [(1.0, index.by_words(q.text)), (index.embedder.weight, index.by_meaning(q.text))] for q in asked
    ]
    out = {}
    for mode, used in (("words", slice(0, 1)), ("vectors", slice(1, 2)), ("hybrid", slice(0, 2))):
        ranks = []
        for q, both in zip(asked, lists, strict=True):
            right = ids[q.path, q.name]
            found = (n for n, (i, _) in enumerate(fuse(both[used]), 1) if i in right)
            ranks.append(next(found, 0))
        n = len(ranks) or 1
        out[mode] = {f"recall@{k}": sum(0 < r <= k for r in ranks) / n for k in (1, 5, 10)}
        out[mode]["mrr"] = sum(1 / r for r in ranks if r) / n
        hard = [r for r, q in zip(ranks, asked, strict=True) if not q.easy]
        out[mode]["hard recall@5"] = sum(0 < r <= 5 for r in hard) / (len(hard) or 1)
    return out
