"""AST rules detecting temporal / data leakage patterns."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, replace

HIGH = "HIGH"
MED = "MED"

FIX = {
    "LEAK001": "Split first with train_test_split, then fit on the training set only "
    "(or wrap the transformer in a Pipeline).",
    "LEAK002": "Use a positive shift for lagged features; a negative shift pulls future values into the row.",
    "LEAK002-MED": "Fine only if this builds the prediction target: drop the last k rows and never use it as a feature.",
    "LEAK003": "Use ffill() (or another causal fill) so only past values are propagated.",
    "LEAK004": "Use center=False (trailing window) so each point only sees the past.",
    "LEAK005": "Compute group statistics on the training period only, or use expanding()/rolling() shifted by one.",
}

RULE_TITLES = {
    "LEAK001": "Transformer fitted before train_test_split",
    "LEAK002": "Negative shift (looks into the future)",
    "LEAK003": "Backward fill (propagates future values)",
    "LEAK004": "Centered rolling window (uses future points)",
    "LEAK005": "groupby().transform() with full-group statistic",
}


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    line: int
    col: int
    snippet: str
    fix: str
    message: str
    path: str = ""
    cell: int | None = None

    def with_location(self, **kw) -> "Finding":
        return replace(self, **kw)


_TRANSFORMER_CLASS = re.compile(r"(Scaler|Imputer|Encoder|Vectorizer)$")
_TRANSFORMER_NAME = re.compile(r"(scaler|imputer|encoder|vectorizer)", re.I)
_PIPELINE_CLASS = re.compile(r"^(Pipeline|make_pipeline|ColumnTransformer|make_column_transformer)$")
_SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)
_STATS = {"mean", "std", "min", "max", "median", "rank"}
_WINDOWED = {"rolling", "expanding", "ewm"}
_STAT_MODULES = {"np", "numpy", "pd", "pandas", "statistics", "builtins"}
_TARGET_NAME = re.compile(r"^(y|target|label)$|^(y|target|label)_|_(target|label)$", re.I)


def _callee_name(call: ast.Call) -> str | None:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _snippet(lines: list[str], lineno: int) -> str:
    text = lines[lineno - 1].strip() if 0 < lineno <= len(lines) else ""
    return text if len(text) <= 100 else text[:97] + "..."


def _make(rule, severity, node, lines, message, fix=None) -> Finding:
    return Finding(
        rule=rule,
        severity=severity,
        line=node.lineno,
        col=node.col_offset,
        snippet=_snippet(lines, node.lineno),
        fix=fix or FIX[rule],
        message=message,
    )


def _scope_nodes(scope: ast.AST):
    """Yield nodes of a scope without descending into nested functions."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        n = stack.pop()
        yield n
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(n))


def _leak001(tree: ast.AST, lines: list[str]) -> list[Finding]:
    out: list[Finding] = []
    for scope in ast.walk(tree):
        if not isinstance(scope, _SCOPES):
            continue
        nodes = list(_scope_nodes(scope))
        transformers: set[str] = set()
        pipelines: set[str] = set()
        for n in nodes:
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and isinstance(n.value, ast.Call):
                cname = _callee_name(n.value) or ""
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                names = [t.id for t in targets if isinstance(t, ast.Name)]
                if _PIPELINE_CLASS.match(cname):
                    pipelines.update(names)
                elif _TRANSFORMER_CLASS.search(cname):
                    transformers.update(names)

        def is_transformer(expr: ast.AST) -> bool:
            if isinstance(expr, ast.Call):
                return bool(_TRANSFORMER_CLASS.search(_callee_name(expr) or ""))
            ident = expr.id if isinstance(expr, ast.Name) else (
                expr.attr if isinstance(expr, ast.Attribute) else None)
            if ident is None or ident in pipelines or "pipe" in ident.lower():
                return False
            return ident in transformers or bool(_TRANSFORMER_NAME.search(ident))

        splits = [n for n in nodes if isinstance(n, ast.Call) and _callee_name(n) == "train_test_split"]
        if not splits:
            continue
        first_end = min((s.end_lineno, s.end_col_offset) for s in splits)
        for n in nodes:
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr in ("fit", "fit_transform")
                    and is_transformer(n.func.value)
                    and (n.lineno, n.col_offset) < first_end):
                out.append(_make(
                    "LEAK001", HIGH, n, lines,
                    f".{n.func.attr}() on a transformer before train_test_split in the same scope"))
    return out


def _target_names(t: ast.AST) -> list[str]:
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, ast.Attribute):
        return [t.attr]
    if isinstance(t, ast.Subscript):
        s = t.slice
        if isinstance(s, ast.Tuple) and s.elts:  # df.loc[:, "target"]
            s = s.elts[-1]
        if isinstance(s, ast.Constant) and isinstance(s.value, str):
            return [s.value]
        return []
    if isinstance(t, (ast.Tuple, ast.List)):
        return [n for e in t.elts for n in _target_names(e)]
    return []


def _assigned_names(node: ast.AST, parents: dict) -> list[str]:
    cur = node
    while cur in parents:
        cur = parents[cur]
        if isinstance(cur, ast.NamedExpr):
            return _target_names(cur.target)
        if isinstance(cur, ast.stmt):
            break
    if isinstance(cur, ast.Assign):
        targets = cur.targets
    elif isinstance(cur, (ast.AnnAssign, ast.AugAssign)):
        targets = [cur.target]
    else:
        return []
    return [n for t in targets for n in _target_names(t)]


def _shift_periods(call: ast.Call) -> ast.AST | None:
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "periods":
            return kw.value
    return None


def _is_negative_literal(e: ast.AST | None) -> bool:
    return (isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub)
            and isinstance(e.operand, ast.Constant)
            and type(e.operand.value) is int and e.operand.value > 0)


def _is_const(e: ast.AST | None, value) -> bool:
    return isinstance(e, ast.Constant) and e.value == value and type(e.value) is type(value)


def _chain_attrs(expr: ast.AST) -> tuple[set[str], ast.Call | None]:
    """Walk down an expression chain; return attribute names seen and the groupby call."""
    seen: set[str] = set()
    cur = expr
    while True:
        if isinstance(cur, ast.Call):
            if isinstance(cur.func, ast.Attribute):
                seen.add(cur.func.attr)
                if cur.func.attr == "groupby":
                    return seen, cur
                cur = cur.func.value
            else:
                return seen, None
        elif isinstance(cur, ast.Attribute):
            seen.add(cur.attr)
            cur = cur.value
        elif isinstance(cur, ast.Subscript):
            cur = cur.value
        else:
            return seen, None


def _root_name(e: ast.AST) -> str | None:
    while isinstance(e, ast.Attribute):
        e = e.value
    return e.id if isinstance(e, ast.Name) else None


def _transform_uses_full_stat(arg: ast.AST) -> bool:
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value in _STATS
    if isinstance(arg, ast.Name):  # min, max, or a name imported from numpy/scipy
        return arg.id in _STATS
    if isinstance(arg, ast.Attribute):  # np.mean, pd.Series.rank, statistics.median
        return arg.attr in _STATS and _root_name(arg) in _STAT_MODULES
    if isinstance(arg, ast.Lambda):
        called = set()
        for n in ast.walk(arg.body):
            if isinstance(n, ast.Call):
                if isinstance(n.func, ast.Attribute):
                    called.add(n.func.attr)
                elif isinstance(n.func, ast.Name):
                    called.add(n.func.id)
        return bool(called & _STATS) and not (called & _WINDOWED)
    return False


def _transform_arg(call: ast.Call) -> ast.AST | None:
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "func":
            return kw.value
    return None


def scan_tree(tree: ast.AST, lines: list[str]) -> list[Finding]:
    parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    out = _leak001(tree, lines)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        attr = node.func.attr
        if attr == "shift" and _is_negative_literal(_shift_periods(node)):
            if any(_TARGET_NAME.search(n) for n in _assigned_names(node, parents)):
                out.append(_make("LEAK002", MED, node, lines,
                                 "negative shift assigned to a target-like variable (horizon target?)",
                                 FIX["LEAK002-MED"]))
            else:
                out.append(_make("LEAK002", HIGH, node, lines,
                                 "negative shift: row receives values from the future"))
        elif attr in ("bfill", "backfill"):
            out.append(_make("LEAK003", MED, node, lines, f".{attr}() fills with later values"))
        elif attr == "fillna" and any(
                kw.arg == "method" and isinstance(kw.value, ast.Constant)
                and kw.value.value in ("bfill", "backfill") for kw in node.keywords):
            out.append(_make("LEAK003", MED, node, lines, "fillna(method='bfill') fills with later values"))
        elif attr == "rolling":
            centered = any(kw.arg == "center" and _is_const(kw.value, True) for kw in node.keywords)
            if len(node.args) >= 3 and _is_const(node.args[2], True):
                centered = True
            if centered:
                out.append(_make("LEAK004", HIGH, node, lines, "rolling(center=True) window includes future rows"))
        elif attr == "transform" and _transform_arg(node) is not None:
            seen, gb = _chain_attrs(node.func.value)
            if gb is not None and not (seen & _WINDOWED) and _transform_uses_full_stat(_transform_arg(node)):
                out.append(_make("LEAK005", MED, node, lines,
                                 "groupby().transform() uses statistics over the whole group (past and future)"))
    out.sort(key=lambda f: (f.line, f.col, f.rule))
    return out


def scan_source(source: str) -> list[Finding]:
    """Scan Python source. Raises SyntaxError if it cannot be parsed."""
    source = source.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    try:
        tree = ast.parse(source)
    except (ValueError, RecursionError, MemoryError) as exc:  # null bytes, absurd nesting
        raise SyntaxError(str(exc) or type(exc).__name__) from exc
    return scan_tree(tree, source.split("\n"))
