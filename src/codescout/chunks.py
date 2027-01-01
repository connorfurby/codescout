"""Cutting source files into searchable pieces, and pieces into words."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    path: str
    name: str  # dotted, such as Queue.put
    kind: str  # function or class
    start: int
    end: int
    code: str
    doc: str


def chunk(path: str, source: str) -> list[Chunk]:
    """One piece per function or method, and one per class for what is outside its methods.

    Cutting along the syntax tree means each result is something you can read by
    itself. Fixed windows of N lines cut functions in half and glue the halves of
    unrelated ones together.
    """
    lines = source.splitlines()
    out: list[Chunk] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = prefix + child.name
                start = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                end = child.end_lineno or child.lineno
                skip: set[int] = set()
                is_class = isinstance(child, ast.ClassDef)
                if is_class:
                    for m in child.body:
                        if isinstance(m, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                            first = min([m.lineno, *(d.lineno for d in m.decorator_list)])
                            skip.update(range(first, (m.end_lineno or m.lineno) + 1))
                            skip.discard(m.lineno)  # keep the "def" line, as an outline
                code = "\n".join(lines[i - 1] for i in range(start, end + 1) if i not in skip)
                out.append(
                    Chunk(
                        path,
                        name,
                        "class" if is_class else "function",
                        start,
                        end,
                        code,
                        ast.get_docstring(child) or "",
                    )
                )
                # Functions inside functions stay part of the outer one.
                if is_class:
                    visit(child, name + ".")
            elif not isinstance(child, ast.expr):
                visit(child, prefix)  # definitions under "if" or "try"

    visit(ast.parse(source), "")
    return out


def strip_docstrings(source: str) -> str:
    """Blank out docstrings, keeping line numbers. Used to make the evaluation fair."""
    lines = source.splitlines()
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Module)
            and ast.get_docstring(node, clean=False) is not None
        ):
            d = node.body[0]
            if isinstance(node, ast.Module) or d.lineno > node.lineno:
                end = d.end_lineno or d.lineno
                for i in range(d.lineno, end + 1):
                    lines[i - 1] = ""
                if len(node.body) == 1 and not isinstance(node, ast.Module):
                    lines[d.lineno - 1] = " " * d.col_offset + "pass"
    return "\n".join(lines)


WORD = re.compile(r"[A-Za-z]+|\d+")
CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+")
STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "if",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
        "def",
        "self",
        "cls",
        "return",
        "none",
        "true",
        "false",
        "not",
        "else",
        "elif",
        "import",
        "class",
        "pass",
    ]
)


def words(text: str) -> list[str]:
    """Lowercase words, with identifiers split: parseHTTPDate gives parse, http, date."""
    out = []
    for w in WORD.findall(text):
        for part in CAMEL.findall(w) or [w]:
            p = part.lower()
            if p not in STOP and (len(p) > 1 or p.isdigit()):
                out.append(stem(p))
    return out


def stem(w: str) -> str:
    """Strip common endings, so that "parses", "parsed" and "parsing" match "parse"."""
    for end in ("ing", "ed", "es", "s", "e"):
        if w.endswith(end) and len(w) - len(end) >= 3 and not w.endswith("ss"):
            w = w[: -len(end)]
            return w[:-1] if end in ("ing", "ed") and w[-1] == w[-2] and w[-1] not in "ls" else w
    return w
