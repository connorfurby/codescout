"""Command line interface."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import psycopg

from .evaluate import evaluate, questions
from .index import Index


def read(root: Path) -> dict[str, str]:
    """Python files under root. In a Git repository, only what Git does not ignore."""
    git = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-zco", "--exclude-standard", "--", "*.py"], capture_output=True
    )
    if git.returncode == 0 and git.stdout:
        paths = [root / os.fsdecode(p) for p in git.stdout.split(b"\0") if p]
    else:
        skip = {"node_modules", "site-packages", "__pycache__", "venv"}
        paths = [
            p
            for p in root.rglob("*.py")
            if not any(x in skip or x.startswith(".") for x in p.relative_to(root).parts)
        ]
    out = {}
    for p in sorted(paths):
        try:
            out[str(p.relative_to(root))] = p.read_text("utf-8")
        except (OSError, UnicodeError):
            print(f"skipping {p}: cannot read it as UTF-8", file=sys.stderr)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="codescout", description="Search Python code by describing what it does."
    )
    p.add_argument(
        "--db",
        default=os.environ.get("DATABASE_URL", "postgresql:///codescout"),
        help="default: $DATABASE_URL",
    )
    p.add_argument("--name", default="default", help="which index, if you keep several")
    sub = p.add_subparsers(dest="command", required=True)
    i = sub.add_parser("index", help="index a directory, or bring its index up to date")
    i.add_argument("path", type=Path)
    i.add_argument("--embedder", help="lsa (default) or a sentence-transformers model")
    i.add_argument("--rebuild", action="store_true", help="start over, which also relearns the lsa vectors")
    s = sub.add_parser("search", help="find code")
    s.add_argument("query", nargs="+")
    s.add_argument("-n", type=int, default=5, help="results")
    s.add_argument("--mode", choices=["hybrid", "words", "vectors"], default="hybrid")
    s.add_argument("--json", action="store_true")
    e = sub.add_parser("eval", help="measure search quality on a codebase, using its docstrings")
    e.add_argument("path", type=Path)
    e.add_argument("--sample", type=int, default=500)
    e.add_argument("--embedder", default="lsa")
    a = p.parse_args(argv)

    try:
        index = Index(a.db, "evaluation" if a.command == "eval" else a.name)
    except (psycopg.Error, ValueError) as err:
        print(f"codescout: {err}", file=sys.stderr)
        return 2
    try:
        if a.command == "search":
            hits = index.search(" ".join(a.query), a.n, a.mode)
            if a.json:
                print(json.dumps([asdict(h) for h in hits], indent=2))
            else:
                for h in hits:
                    print(f"{h.path}:{h.first_line}  {h.name}")
                    print("\n".join("    " + line for line in h.code.splitlines()[:6]) + "\n")
            return 0 if hits else 1
        files = read(a.path)
        if not files:
            print(f"codescout: no Python files in {a.path}", file=sys.stderr)
            return 2
        start = time.perf_counter()
        if a.command == "index":
            if a.rebuild:
                index.drop()
            r = index.update(files, a.embedder)
            print(
                f"{len(files)} files: {r['changed']} changed, {r['removed']} removed, "
                f"{r['unreadable']} not parseable; "
                f"{r['chunks']} chunks indexed in {time.perf_counter() - start:.1f}s"
            )
        else:
            index.drop()
            r = index.update(files, a.embedder, docstrings=False)
            asked = questions(files, a.sample)
            print(
                f"{r['chunks']} chunks from {len(files)} files, {len(asked)} questions "
                f"({sum(not q.easy for q in asked)} hard)"
            )
            for mode, m in evaluate(index, asked).items():
                print(f"{mode:8} " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))
            index.drop()
        return 0
    except LookupError as err:
        print(f"codescout: {err}", file=sys.stderr)
        return 2
    finally:
        index.close()


if __name__ == "__main__":
    sys.exit(main())
