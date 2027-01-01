# codescout

Search Python code by describing what it does, without knowing its name.

```
$ codescout search delete a directory and everything in it
tempfile.py:919  TemporaryDirectory
...
$ codescout search wait for several threads to reach the same point
threading.py:641  Event.wait
threading.py:675  Barrier
```

(From the Python standard library.)

## Use

Needs PostgreSQL with [pgvector](https://github.com/pgvector/pgvector). `docker compose up -d` starts one.

```sh
pip install "codescout @ git+https://github.com/connorfurby/codescout"
export DATABASE_URL=postgresql://postgres:postgres@localhost/postgres

codescout index ~/code/myproject     # run again after changes: only changed files are redone
codescout search parse a date from a string
codescout eval ~/code/myproject      # how good is it on this code?
```

## How it works

1. **Cutting.** The syntax tree gives one piece per function, method and class. Cutting every 50 lines instead would split functions in half.
2. **Word search (BM25).** Rare words count for more, and long functions get no advantage. Names are split first: `parseHTTPDate` becomes *parse*, *http*, *date*. It is written in SQL over an inverted index, and a test compares it with the formula.
3. **Vector search.** Words that are used in the same functions get similar vectors (latent semantic analysis, learned from your code). pgvector finds the nearest ones.
4. **Combining.** The two scores are on unrelated scales, so their *ranks* are added instead (weighted reciprocal rank fusion).

## Does it work? An honest answer

**How it was measured:** take the docstrings out of the code, index what is left, search for each docstring's first sentence, and see whether its function is found. On the Python 3.13 standard library (15,369 pieces, 1,000 questions):

| | in the top 1 | in the top 5 | in the top 10 |
|---|---:|---:|---:|
| Words only | **26.2%** | 47.8% | 56.3% |
| Vectors only | 11.9% | 27.0% | 36.2% |
| Both (default) | 24.1% | 47.8% | **56.8%** |

So on this test **the vectors add nothing worth having.** With equal weights they made it clearly worse: 39.1% in the top 5. I then chose the weight (0.1) on *other* code, a set of pip packages, where it gave 52.9% against 51.7%. That small gain did not carry over.

The likely reason is that these vectors only know the code they were built from. A pretrained model knows much more English:

```sh
pip install "codescout[neural] @ git+https://github.com/connorfurby/codescout"
codescout index . --embedder all-MiniLM-L6-v2 --rebuild
codescout eval . --embedder all-MiniLM-L6-v2
```

I have not measured that yet.

Two things to keep in mind: docstrings use the same words as the code more often than a real question would, which helps word search. And only one answer counts as right, even when another function fits as well.

Indexing the standard library took 27 s, and 0.4 s when nothing had changed.

## Tests

`pip install -e ".[dev]" && pytest`. Set `DATABASE_URL`, or the tests that need the database are skipped.

## Limits

Python only. Common words in your question that the code never uses are ignored.
