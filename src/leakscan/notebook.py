"""Read .ipynb files and scan their code cells."""

from __future__ import annotations

import ast
import json

from .rules import Finding, scan_tree


class NotebookError(ValueError):
    """The notebook as a whole cannot be read."""


def _cell_text(source) -> str:
    if isinstance(source, str):
        return source
    if isinstance(source, list):
        return "".join(s if isinstance(s, str) else str(s) for s in source)
    return ""


def _clean_cell(source) -> list[str] | None:
    """Return the cell's lines with magics neutralised, or None for a %% cell magic."""
    text = _cell_text(source).lstrip("﻿")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    first = next((ln for ln in lines if ln.strip()), "")
    if first.lstrip().startswith("%%"):
        return None
    out = []
    for ln in lines:
        stripped = ln.lstrip()
        if stripped.startswith(("%", "!")):
            out.append(ln[: len(ln) - len(stripped)] + "pass")
        else:
            out.append(ln)
    return out


def _parse(lines: list[str]) -> ast.AST:
    try:
        return ast.parse("\n".join(lines))
    except (ValueError, RecursionError, MemoryError) as exc:
        raise SyntaxError(str(exc) or type(exc).__name__) from exc


def scan_notebook(text: str) -> tuple[list[Finding], list[str]]:
    """Scan notebook JSON: an object whose 'cells' key is a list of cells.

    Cells share one namespace, as in a running kernel. Findings carry the cell
    number (1-based position in the notebook) and the line inside that cell.
    Returns (findings, warnings). Raises NotebookError if the notebook itself
    is unreadable.
    """
    try:
        nb = json.loads(text.lstrip("﻿"))
    except (ValueError, RecursionError) as exc:
        raise NotebookError(f"invalid JSON ({exc})") from exc
    if not isinstance(nb, dict) or "cells" not in nb:
        raise NotebookError("no 'cells' key (expected a JSON object with a list of cells)")
    cells = nb["cells"]
    if not isinstance(cells, list):
        raise NotebookError("'cells' is not a list")

    warnings: list[str] = []
    parsed: list[tuple[int, list[str]]] = []  # (cell_number, lines)
    for number, cell in enumerate(cells, start=1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        lines = _clean_cell(cell.get("source"))
        if lines is None or not any(ln.strip() for ln in lines):
            continue
        try:
            _parse(lines)
        except SyntaxError as exc:
            warnings.append(f"cell {number}: skipped, cannot parse ({exc.msg}, line {exc.lineno})")
            continue
        parsed.append((number, lines))

    findings: list[Finding] = []
    all_lines = [ln for _, lines in parsed for ln in lines]
    tree = _parse(all_lines)  # each cell parsed alone, so the concatenation parses too

    spans = []
    offset = 1
    for number, lines in parsed:
        spans.append((number, offset, len(lines)))
        offset += len(lines)
    for f in scan_tree(tree, all_lines):
        for number, start, n in spans:
            if start <= f.line < start + n:
                findings.append(f.with_location(cell=number, line=f.line - start + 1))
                break
    return findings, warnings
