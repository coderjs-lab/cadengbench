"""Bounded AST parsing and traversal for source-provided CadQuery programs."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from contextlib import contextmanager
import io
import sys
import threading
import tokenize
from typing import Any, Mapping


MAX_CADQUERY_AST_NODES = 500_000
MAX_CADQUERY_FLUENT_SEGMENTS = 2_500
MAX_CADQUERY_PARSE_RECURSION = 50_000


# ``sys.setrecursionlimit`` is process-global, so parsers must not overlap its
# temporary mutation and restoration.
_CADQUERY_AST_RECURSION_LIMIT_LOCK = threading.RLock()


@contextmanager
def cadquery_ast_recursion_budget(source: str) -> Iterator[None]:
    """Temporarily raise recursion only for a bounded fluent CadQuery source."""

    try:
        fluent_segments = sum(
            token.type == tokenize.OP and token.string == "."
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
        )
    except tokenize.TokenError as exc:
        raise SyntaxError("CadQuery source tokenization failed") from exc
    if fluent_segments > MAX_CADQUERY_FLUENT_SEGMENTS:
        raise ValueError("CadQuery fluent call chain exceeds the frozen limit")
    with _CADQUERY_AST_RECURSION_LIMIT_LOCK:
        previous = sys.getrecursionlimit()
        required = max(previous, 4_000, fluent_segments * 16 + 2_000)
        if required > MAX_CADQUERY_PARSE_RECURSION:
            raise ValueError("CadQuery source exceeds the parser recursion limit")
        try:
            if required != previous:
                sys.setrecursionlimit(required)
            yield
        finally:
            if required != previous:
                sys.setrecursionlimit(previous)


def walk_cadquery_ast(root: ast.AST) -> Iterator[ast.AST]:
    """Traverse in deterministic pre-order without Python recursion."""

    stack = [root]
    observed = 0
    while stack:
        node = stack.pop()
        observed += 1
        if observed > MAX_CADQUERY_AST_NODES:
            raise ValueError("CadQuery AST exceeds the frozen node limit")
        yield node
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def parse_cadquery_ast(source: str) -> ast.Module:
    """Parse source and enforce the shared size and recursion contract."""

    with cadquery_ast_recursion_budget(source):
        tree = ast.parse(source)
    for _ in walk_cadquery_ast(tree):
        pass
    return tree


def call_name(node: ast.Call) -> str:
    """Return the terminal name of a direct or fluent call."""

    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return "unknown"


def numeric_literal_span(node: ast.Constant) -> dict[str, int]:
    """Return a stable UTF-8 source span for one numeric literal."""

    if (
        node.end_lineno is None
        or node.end_col_offset is None
        or not isinstance(node.value, (int, float))
        or isinstance(node.value, bool)
    ):
        raise ValueError("CadQuery numeric literal lacks a complete source span")
    return {
        "start_line": int(node.lineno),
        "start_col": int(node.col_offset),
        "end_line": int(node.end_lineno),
        "end_col": int(node.end_col_offset),
    }


def _utf8_offset(source: str, line: int, column: int) -> int:
    lines = source.splitlines(keepends=True)
    if line < 1 or line > len(lines):
        raise ValueError("CadQuery source span line is outside the source")
    prefix = b"".join(value.encode("utf-8") for value in lines[: line - 1])
    encoded_line = lines[line - 1].encode("utf-8")
    if column < 0 or column > len(encoded_line):
        raise ValueError("CadQuery source span column is outside the source")
    return len(prefix) + column


def replace_numeric_call_argument(
    source: str,
    binding: Mapping[str, Any],
    value: float,
) -> str:
    """Replace exactly one frozen numeric call argument without rewriting source."""

    tree = parse_cadquery_ast(source)
    expected_call = str(binding["call"])
    expected_occurrence = int(binding["occurrence"])
    argument_index = int(binding["argument_index"])
    expected_pointer = binding.get("source_pointer")
    expected_span = binding.get("source_span")
    expected_base = binding.get("base_value")
    occurrence = 0
    target: ast.Constant | None = None
    for node in walk_cadquery_ast(tree):
        if not isinstance(node, ast.Call) or call_name(node) != expected_call:
            continue
        if occurrence == expected_occurrence:
            if argument_index >= len(node.args):
                raise ValueError("qualified CadQuery binding argument disappeared")
            argument = node.args[argument_index]
            if (
                not isinstance(argument, ast.Constant)
                or not isinstance(argument.value, (int, float))
                or isinstance(argument.value, bool)
            ):
                raise ValueError("qualified CadQuery binding is no longer numeric")
            target = argument
            break
        occurrence += 1
    if target is None:
        raise ValueError("qualified CadQuery binding could not be replayed")

    observed_pointer = f"line:{target.lineno}:col:{target.col_offset}"
    observed_span = numeric_literal_span(target)
    if expected_pointer is not None and str(expected_pointer) != observed_pointer:
        raise ValueError("qualified CadQuery source pointer drifted")
    if expected_span is not None and dict(expected_span) != observed_span:
        raise ValueError("qualified CadQuery source span drifted")
    if isinstance(expected_base, (int, float)) and not isinstance(expected_base, bool):
        if float(target.value) != float(expected_base):
            raise ValueError("qualified CadQuery base literal drifted")

    encoded = source.encode("utf-8")
    start = _utf8_offset(
        source, observed_span["start_line"], observed_span["start_col"]
    )
    end = _utf8_offset(source, observed_span["end_line"], observed_span["end_col"])
    replacement = repr(float(value)).encode("ascii")
    return (encoded[:start] + replacement + encoded[end:]).decode("utf-8")
