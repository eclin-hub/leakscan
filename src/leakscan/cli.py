"""Command line interface for leakscan."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .notebook import NotebookError, scan_notebook
from .rules import HIGH, MED, Finding, scan_source

_SKIP_DIRS = {"__pycache__", "node_modules", "venv", "site-packages"}
_RANK = {HIGH: 2, MED: 1}
_THRESHOLD = {"high": 2, "med": 1, "none": None}


def _collect(paths: list[str]) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    seen: set[Path] = set()
    bad: list[str] = []

    def add(f: Path) -> None:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            files.append(f)

    for p in paths:
        path = Path(p)
        if path.is_dir():
            for f in sorted(path.rglob("*")):
                rel = f.relative_to(path).parts[:-1]
                if any(part.startswith(".") or part in _SKIP_DIRS for part in rel):
                    continue
                if f.is_file() and f.suffix in (".py", ".ipynb"):
                    add(f)
        elif path.is_file():
            if path.suffix in (".py", ".ipynb"):
                add(path)
            else:
                bad.append(f"{path.as_posix()}: not a .py or .ipynb file")
        else:
            bad.append(f"{path.as_posix()}: no such file or directory")
    return files, bad


def _scan_file(path: Path) -> tuple[list[Finding], list[str], list[str]]:
    """Return (findings, warnings, errors) for one file; never raises."""
    shown = path.as_posix()
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        return [], [], [f"{shown}: cannot read ({exc.__class__.__name__})"]
    warnings: list[str] = []
    try:
        if path.suffix == ".ipynb":
            findings, notes = scan_notebook(text)
            warnings = [f"{shown}: {n}" for n in notes]
        else:
            findings = scan_source(text)
    except NotebookError as exc:
        return [], [], [f"{shown}: not a readable notebook: {exc}"]
    except SyntaxError as exc:
        return [], [], [f"{shown}: cannot parse ({exc.msg}, line {exc.lineno})"]
    except Exception as exc:  # last resort: report, do not dump a traceback
        return [], [], [f"{shown}: internal error ({exc.__class__.__name__}: {exc})"]
    return [f.with_location(path=shown) for f in findings], warnings, []


def _location(f: Finding) -> str:
    if f.cell is not None:
        return f"{f.path}  cell {f.cell}, line {f.line}"
    return f"{f.path}:{f.line}"


def _format_text(findings: list[Finding], had_errors: bool = False) -> str:
    out = []
    for f in findings:
        out.append(f"{_location(f)}  {f.severity}  {f.rule}  {f.message}")
        out.append(f"    | {f.snippet}")
        out.append(f"    fix: {f.fix}")
    high = sum(f.severity == HIGH for f in findings)
    med = sum(f.severity == MED for f in findings)
    if findings:
        out.append("")
        out.append(f"{len(findings)} finding(s): {high} HIGH, {med} MED")
    elif had_errors:
        out.append("No leaks found in the files that could be scanned.")
    else:
        out.append("No leaks found.")
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="leakscan",
        description="Static detection of temporal leakage in .py files and .ipynb notebooks.",
        epilog="Exit codes: 0 ok, 1 leak at or above --fail-on, "
        "2 usage error or a file that could not be read or parsed.",
    )
    p.add_argument("paths", nargs="+", metavar="path", help="files or directories to scan")
    p.add_argument("--format", choices=["text", "json"], default="text")
    p.add_argument("--fail-on", type=str.lower, choices=["high", "med", "none"], default="high",
                   help="lowest severity that makes the exit code 1 (default: high)")
    p.add_argument("--version", action="version", version=f"leakscan {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)  # exits with 2 on usage error

    files, bad = _collect(args.paths)
    if bad:
        for msg in bad:
            print(f"leakscan: error: {msg}", file=sys.stderr)
        return 2

    findings: list[Finding] = []
    warnings: list[str] = []
    errors: list[str] = []
    for f in files:
        got, warns, errs = _scan_file(f)
        findings.extend(got)
        warnings.extend(warns)
        errors.extend(errs)

    if args.format == "json":
        print(json.dumps({"findings": [asdict(f) for f in findings],
                          "warnings": warnings, "errors": errors}, indent=2))
    else:
        print(_format_text(findings, bool(errors)))
    for w in warnings:
        print(f"leakscan: warning: {w}", file=sys.stderr)
    for e in errors:
        print(f"leakscan: error: {e}", file=sys.stderr)

    if errors:
        return 2
    threshold = _THRESHOLD[args.fail_on]
    if threshold is not None and any(_RANK[f.severity] >= threshold for f in findings):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
