from __future__ import annotations

import math
import os
from collections import Counter

import numpy as np
import pytest

from codescout.chunks import chunk, strip_docstrings, words
from codescout.cli import main
from codescout.embed import LSA
from codescout.evaluate import evaluate, questions
from codescout.index import Index, describe, fuse

FILES = {
    "store.py": '''
import os

class Store:
    """Keeps records on disk."""
    limit = 10

    @property
    def size(self):
        return len(self.rows)

    def remove_record(self, key):
        """Delete one record from the table for good."""
        del self.rows[key]

if os.name == "posix":
    def lock_file(f):
        """Stop other processes from using the file at once."""
        fcntl.flock(f, 2)
''',
    "net.py": '''
async def fetchURL(url):
    """Download a page and give back its text."""
    def helper(): ...
    return await get(url)

def parse_date(text):
    """Turn a string into a date object."""
    return strptime(text)
''',
}


def test_chunks_follow_the_syntax():
    got = {c.name: c for p, s in FILES.items() for c in chunk(p, s)}
    assert list(got) == ["Store", "Store.size", "Store.remove_record", "lock_file", "fetchURL", "parse_date"]
    assert got["Store.size"].code.strip().startswith("@property")
    assert (got["Store.size"].start, got["Store.size"].end) == (8, 10)
    assert "limit = 10" in got["Store"].code and "def remove_record" in got["Store"].code
    assert "del self.rows" not in got["Store"].code
    assert "helper" in got["fetchURL"].code


def test_strip_docstrings():
    src = FILES["store.py"]
    bare = strip_docstrings(src)
    assert "Delete one record" not in bare and len(bare.splitlines()) == len(src.splitlines())
    assert [(c.name, c.start) for c in chunk("x", bare)] == [(c.name, c.start) for c in chunk("x", src)]
    chunk("x", strip_docstrings('def f():\n    """Only this."""\n'))


def test_words():
    assert words("parseHTTPDate max_retries2") == ["pars", "http", "dat", "max", "retri", "2"]
    for group in (
        ["parse", "parses", "parsed", "parsing"],
        ["stop", "stops", "stopped", "stopping"],
        ["file", "files"],
    ):
        assert len({words(w)[0] for w in group}) == 1, group


def test_fuse():
    assert [i for i, _ in fuse([(1, [1, 2, 3]), (1, [2, 3, 4])])] == [2, 3, 1, 4]
    assert [i for i, _ in fuse([(1, [1, 2, 3]), (0.01, [3, 2, 1])])] == [1, 2, 3]
    assert fuse([]) == []


def test_lsa_learns_words_used_alike():
    texts = ["delete row table", "remove row table", "delete entry", "remove entry"]
    texts += ["open socket network", "close socket network", "socket port"]
    texts *= 2
    e = LSA(2)  # so few that it has to merge words used alike
    e.fit(texts)
    a, b, c = e.embed(["delete", "remove", "network"])
    assert a @ b > 0.8 > 0.2 > abs(a @ c)
    copy = LSA()
    copy.restore(e.dump())
    assert np.allclose(copy.embed(texts), e.embed(texts), atol=1e-5)
    assert not e.embed(["unheard"]).any()


@pytest.fixture
def index():
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("set DATABASE_URL")
    i = Index(url, f"test_{os.getpid()}")
    i.drop()
    yield i
    i.drop()
    i.close()


def test_search(index):
    index.update(FILES)
    for mode in ("hybrid", "words"):
        assert index.search("remove a record", mode=mode)[0].name == "Store.remove_record"
        assert index.search("fetch url", mode=mode)[0].name == "fetchURL"
    assert index.search("zzz qqq") == []


def test_bm25_matches_the_formula(index):
    index.update(FILES)
    docs = {c.name: Counter(words(describe(c))) for p, s in FILES.items() for c in chunk(p, s)}
    average = sum(d.total() for d in docs.values()) / len(docs)
    terms = set(words("return the text of a record file"))

    def score(d):
        total = 0.0
        for t in terms & d.keys():
            df = sum(t in other for other in docs.values())
            total += (
                math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
                * d[t]
                * 2.2
                / (d[t] + 1.2 * (0.25 + 0.75 * d.total() / average))
            )
        return total

    want = sorted((n for n in docs if score(docs[n])), key=lambda n: -score(docs[n]))
    assert [h.name for h in index.search("return the text of a record file", 10, "words")] == want


def test_updates_touch_only_what_changed(index):
    index.update(FILES)
    before = dict(index.db.execute("SELECT name, id FROM chunks").fetchall())
    assert index.update(FILES)["changed"] == 0
    r = index.update(
        {"net.py": FILES["net.py"], "store.py": "def brand_new():\n    return 1\n", "bad.py": "def ("}
    )
    assert (r["changed"], r["removed"], r["unreadable"]) == (2, 0, 1)
    after = dict(index.db.execute("SELECT name, id FROM chunks").fetchall())
    assert after["parse_date"] == before["parse_date"] and "Store" not in after and "brand_new" in after
    assert index.update({"net.py": FILES["net.py"]})["removed"] == 2
    assert index.db.execute(
        "SELECT count(*) FROM postings WHERE chunk NOT IN (SELECT id FROM chunks)"
    ).fetchone() == (0,)


def test_failed_update_changes_nothing(index, monkeypatch):
    index.update(FILES)
    monkeypatch.setattr(index, "_insert", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        index.update({"new.py": "def f(): pass"})
    assert index.search("remove record")[0].name == "Store.remove_record"


def test_evaluation_hides_the_answers(index):
    index.update(FILES, docstrings=False)
    asked = questions(FILES, 10)
    assert len(asked) == 4
    assert index.db.execute("SELECT count(*) FROM chunks WHERE code LIKE '%for good%'").fetchone() == (0,)
    got = evaluate(index, asked)
    assert set(got) == {"words", "vectors", "hybrid"} and 0 < got["hybrid"]["recall@5"] <= 1


def test_cli(index, tmp_path, capsys):
    for n, s in FILES.items():
        (tmp_path / n).write_text(s)
    args = ["--db", os.environ["DATABASE_URL"], "--name", index.schema.removeprefix("codescout_")]
    assert main([*args, "search", "x"]) == 2
    assert main([*args, "index", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main([*args, "search", "lock", "file"]) == 0
    assert capsys.readouterr().out.startswith("store.py:17  lock_file")
