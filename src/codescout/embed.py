"""Turning text into vectors, so that similar meanings end up close together."""

from __future__ import annotations

import io
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from .chunks import words

Matrix = NDArray[np.float32]


class Embedder(Protocol):
    name: str
    dimensions: int
    weight: float  # how much its ranking counts next to the word ranking

    def fit(self, texts: Sequence[str]) -> None: ...
    def embed(self, texts: Sequence[str]) -> Matrix: ...
    def dump(self) -> bytes: ...
    def restore(self, data: bytes) -> None: ...


def _unit(m: NDArray[Any]) -> Matrix:
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    return np.asarray(m / np.where(norm == 0, 1, norm), dtype=np.float32)


class LSA:
    """Latent semantic analysis, learned from the code being indexed.

    Words used in the same functions get similar vectors. So "delete" can find
    code that only says "remove", if this codebase uses both in similar places.
    It needs no download, no GPU and a few seconds, but knows only this code.
    """

    name = "lsa"
    weight = 0.1  # chosen on other code than the README reports on

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions
        self.vocabulary: dict[str, int] = {}
        self.idf: NDArray[Any] = np.zeros(0)
        self.components: NDArray[Any] = np.zeros((0, dimensions))

    def _counts(self, texts: Sequence[str]) -> Any:
        from scipy.sparse import csr_matrix

        rows, cols = [], []
        for i, t in enumerate(texts):
            for w in words(t):
                if (j := self.vocabulary.get(w)) is not None:
                    rows.append(i)
                    cols.append(j)
        m = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(texts), len(self.vocabulary)))
        m.data = 1 + np.log(m.data)  # a word used ten times is not ten times as relevant
        return m

    def fit(self, texts: Sequence[str]) -> None:
        from sklearn.decomposition import TruncatedSVD

        seen: dict[str, int] = {}
        for t in texts:
            for w in set(words(t)):
                seen[w] = seen.get(w, 0) + 1
        common = sorted(w for w, n in seen.items() if n >= 2)
        self.vocabulary = {w: i for i, w in enumerate(common)}
        self.idf = np.log((1 + len(texts)) / (1 + np.array([seen[w] for w in common], dtype=float))) + 1
        k = min(self.dimensions, len(common) - 1, len(texts) - 1)
        self.components = np.zeros((len(common), self.dimensions))
        if k > 0:
            m = self._weigh(self._counts(texts))
            self.components[:, :k] = TruncatedSVD(k, random_state=0).fit(m).components_.T

    def _weigh(self, m: Any) -> Any:
        from sklearn.preprocessing import normalize

        return normalize(m.multiply(self.idf).tocsr())

    def embed(self, texts: Sequence[str]) -> Matrix:
        return _unit(np.asarray(self._weigh(self._counts(texts)) @ self.components))

    def dump(self) -> bytes:
        f = io.BytesIO()
        np.savez_compressed(
            f,
            words=np.array(list(self.vocabulary), dtype=str),
            idf=self.idf,
            components=self.components.astype(np.float32),
        )
        return f.getvalue()

    def restore(self, data: bytes) -> None:
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            self.vocabulary = {str(w): i for i, w in enumerate(z["words"])}
            self.idf, self.components = z["idf"], z["components"]
            self.dimensions = self.components.shape[1]


class Neural:
    """A pretrained sentence-transformers model. Knows English and code in general."""

    weight = 1.0

    def __init__(self, model: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.model = SentenceTransformer(model)
        self.dimensions = int(self.model.get_sentence_embedding_dimension())

    def fit(self, texts: Sequence[str]) -> None: ...

    def embed(self, texts: Sequence[str]) -> Matrix:
        return _unit(np.asarray(self.model.encode(list(texts), batch_size=64)))

    def dump(self) -> bytes:
        return b""

    def restore(self, data: bytes) -> None: ...


def make(name: str) -> Embedder:
    return LSA() if name == "lsa" else Neural(name)
