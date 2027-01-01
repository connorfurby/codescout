"""The index, in PostgreSQL with pgvector."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from . import embed
from .chunks import Chunk, chunk, strip_docstrings, words

SCHEMA = """
CREATE TABLE meta (embedder text NOT NULL, model bytea NOT NULL);
CREATE TABLE files (path text PRIMARY KEY, sha text NOT NULL);
CREATE TABLE chunks (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    path       text NOT NULL REFERENCES files ON DELETE CASCADE,
    name       text NOT NULL,
    kind       text NOT NULL,
    first_line int  NOT NULL,
    last_line  int  NOT NULL,
    code       text NOT NULL,
    length     int  NOT NULL,
    embedding  vector({dimensions}) NOT NULL
);
CREATE INDEX ON chunks (path);
CREATE INDEX ON chunks USING hnsw (embedding vector_ip_ops);
-- An inverted index: for each word, which chunks have it and how often.
CREATE TABLE postings (
    term  text   NOT NULL,
    chunk bigint NOT NULL REFERENCES chunks ON DELETE CASCADE,
    tf    int    NOT NULL,
    PRIMARY KEY (term, chunk) INCLUDE (tf)  -- so that the index alone answers a lookup
);
CREATE INDEX ON postings (chunk);
"""

# BM25, the standard formula for ranking by words. A rare word counts for more
# than a common one (ln), each repeat of a word adds less than the one before,
# and long chunks get no advantage for having more words (length / average).
BM25 = """
WITH totals AS (SELECT count(*)::float8 AS n, avg(length)::float8 AS average FROM chunks),
matching AS (
    SELECT p.chunk, p.tf, count(*) OVER (PARTITION BY p.term)::float8 AS df
    FROM postings p WHERE p.term = ANY (%(terms)s))
SELECT m.chunk
FROM matching m JOIN chunks c ON c.id = m.chunk CROSS JOIN totals t
GROUP BY m.chunk
ORDER BY sum(ln(1 + (t.n - m.df + 0.5) / (m.df + 0.5))
    * m.tf * 2.2 / (m.tf + 1.2 * (0.25 + 0.75 * c.length / t.average))) DESC, m.chunk
LIMIT %(limit)s
"""


@dataclass(frozen=True)
class Hit:
    path: str
    name: str
    kind: str
    first_line: int
    last_line: int
    code: str
    score: float


def describe(c: Chunk) -> str:
    """The text that gets indexed. The name says the most, so it counts three times."""
    return f"{Path(c.path).stem} {c.name} {c.name} {c.code}"


def fuse(rankings: Iterable[tuple[float, list[int]]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: a result scores weight / (k + rank) in every list it is in.

    Word scores and vector distances are on unrelated scales, so adding them up
    makes no sense. Ranks can be added, and results that both methods like win.
    """
    scores: dict[int, float] = {}
    for weight, ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda s: (-s[1], s[0]))


class Index:
    def __init__(self, url: str, name: str = "default") -> None:
        if not re.fullmatch(r"[a-z0-9_]{1,40}", name):
            raise ValueError("an index name may use a-z, 0-9 and _")
        self.schema = f"codescout_{name}"
        self.db = psycopg.connect(url, autocommit=True)
        self.db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self.db.execute(sql.SQL("SET search_path = {}, public").format(sql.Identifier(self.schema)))
        # Look at more candidates than the default 40, or results get worse
        # whenever more than 40 are asked for.
        self.db.execute("SET hnsw.ef_search = 200")
        self._embedder: embed.Embedder | None = None

    def close(self) -> None:
        self.db.close()

    def drop(self) -> None:
        self.db.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self.schema)))
        self._embedder = None

    def exists(self) -> bool:
        row = self.db.execute("SELECT to_regclass(%s)", (f"{self.schema}.meta",)).fetchone()
        return row is not None and row[0] is not None

    @property
    def embedder(self) -> embed.Embedder:
        if self._embedder is None:
            row = self.db.execute("SELECT embedder, model FROM meta").fetchone() if self.exists() else None
            if row is None:
                raise LookupError("there is no index yet: run 'codescout index' first")
            self._embedder = embed.make(row[0])
            self._embedder.restore(row[1])
        return self._embedder

    def update(
        self, files: Mapping[str, str], embedder: str | None = None, docstrings: bool = True
    ) -> dict[str, int]:
        """Make the index match these files. Unchanged files are not touched.

        Everything happens in one transaction: searches see the old index until
        the new one is complete, and a failure changes nothing.
        """
        with self.db.transaction():
            fresh = not self.exists() or (embedder is not None and self.embedder.name != embedder)
            if fresh:
                self.drop()
                self.db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
            old: dict[str, str] = (
                {} if fresh else dict(self.db.execute("SELECT path, sha FROM files").fetchall())
            )
            new = {p: hashlib.sha256(s.encode()).hexdigest() for p, s in files.items()}
            changed = [p for p in files if old.get(p) != new[p]]
            gone = [p for p in old if p not in new]
            pieces: list[Chunk] = []
            skipped = 0
            for p in changed:
                try:
                    pieces += chunk(p, files[p] if docstrings else strip_docstrings(files[p]))
                except (SyntaxError, ValueError, RecursionError):
                    skipped += 1  # not valid for this version of Python
            texts = [describe(c) for c in pieces]
            if fresh:
                self._embedder = embed.make(embedder or "lsa")
                self._embedder.fit(texts)
                self.db.execute(SCHEMA.format(dimensions=self._embedder.dimensions))
                self.db.execute(
                    "INSERT INTO meta VALUES (%s, %s)", (self._embedder.name, self._embedder.dump())
                )
            self.db.execute("DELETE FROM files WHERE path = ANY (%s)", (changed + gone,))
            self._insert(changed, new, pieces, texts)
        self.db.execute("ANALYZE")
        return {"changed": len(changed), "removed": len(gone), "unreadable": skipped, "chunks": len(pieces)}

    def _insert(
        self, paths: list[str], sha: Mapping[str, str], pieces: list[Chunk], texts: list[str]
    ) -> None:
        cur = self.db.cursor()
        with cur.copy("COPY files FROM STDIN") as copy:
            for p in paths:
                copy.write_row((p, sha[p]))
        if not pieces:
            return
        vectors = self.embedder.embed(texts)
        counts = [Counter(words(t)) for t in texts]
        ids = [
            r[0]
            for r in cur.execute(
                "SELECT nextval(pg_get_serial_sequence('chunks', 'id')) FROM generate_series(1, %s)",
                (len(pieces),),
            )
        ]
        with cur.copy(
            "COPY chunks (id, path, name, kind, first_line, last_line, code, length, embedding) FROM STDIN"
        ) as copy:
            for i, c, n, v in zip(ids, pieces, counts, vectors, strict=True):
                code = c.code.replace("\0", "")  # PostgreSQL text cannot hold it
                copy.write_row((i, c.path, c.name, c.kind, c.start, c.end, code, n.total(), _vector(v)))
        with cur.copy("COPY postings (term, chunk, tf) FROM STDIN") as copy:
            for i, n in zip(ids, counts, strict=True):
                for term, tf in n.items():
                    copy.write_row((term, i, tf))

    def by_words(self, query: str, depth: int = 100) -> list[int]:
        rows = self.db.execute(BM25, {"terms": sorted(set(words(query))), "limit": depth})
        return [r[0] for r in rows]

    def by_meaning(self, query: str, depth: int = 100) -> list[int]:
        v = self.embedder.embed([query])[0]
        if not v.any():  # it knows none of the words
            return []
        nearest = "SELECT id FROM chunks ORDER BY embedding <#> %s::vector LIMIT %s"
        return [r[0] for r in self.db.execute(nearest, (_vector(v), depth))]

    def search(self, query: str, limit: int = 5, mode: str = "hybrid") -> list[Hit]:
        _ = self.embedder  # a clear error when there is no index
        depth = max(100, limit)
        rankings = []
        if mode in ("hybrid", "words"):
            rankings.append((1.0, self.by_words(query, depth)))
        if mode in ("hybrid", "vectors"):
            rankings.append((self.embedder.weight, self.by_meaning(query, depth)))
        best = fuse(rankings)[:limit]
        columns = "SELECT id, path, name, kind, first_line, last_line, code FROM chunks WHERE id = ANY (%s)"
        found = self.db.cursor(row_factory=dict_row).execute(columns, ([i for i, _ in best],))
        rows = {r.pop("id"): r for r in found}
        return [Hit(**rows[i], score=s) for i, s in best]


def _vector(v: Any) -> str:
    return "[" + ",".join(f"{x:.6g}" for x in v) + "]"
