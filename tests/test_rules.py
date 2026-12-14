import contextlib
import io
import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import leakscan  # noqa: E402
from leakscan.cli import main  # noqa: E402
from leakscan.notebook import NotebookError, scan_notebook  # noqa: E402
from leakscan.rules import scan_source  # noqa: E402


def rules(src):
    return [(f.rule, f.severity) for f in scan_source(src)]


class Leak001(unittest.TestCase):
    def test_fit_before_split(self):
        src = "s = StandardScaler()\nX = s.fit_transform(X)\na, b = train_test_split(X)\n"
        self.assertEqual(rules(src), [("LEAK001", "HIGH")])

    def test_fit_after_split_ok(self):
        src = "a, b = train_test_split(X)\ns = StandardScaler()\ns.fit_transform(a)\n"
        self.assertEqual(rules(src), [])

    def test_inline_constructor_and_nested_in_split(self):
        src = "a, b = train_test_split(StandardScaler().fit_transform(X))\n"
        self.assertEqual(rules(src), [("LEAK001", "HIGH")])

    def test_all_transformer_kinds(self):
        for cls in ("MinMaxScaler", "SimpleImputer", "OneHotEncoder", "TfidfVectorizer"):
            src = f"t = {cls}()\nt.fit(X)\na, b = train_test_split(X)\n"
            self.assertEqual(rules(src), [("LEAK001", "HIGH")], cls)

    def test_annotated_assignment(self):
        src = "s: StandardScaler = StandardScaler()\ns.fit(X)\na, b = train_test_split(X)\n"
        self.assertEqual(rules(src), [("LEAK001", "HIGH")])

    def test_estimator_fit_not_flagged(self):
        src = (
            "model = LogisticRegression()\nmodel.fit(X, y)\n"
            "KMeans(3).fit(X)\nclf = RandomForestClassifier()\nclf.fit_predict(X)\n"
            "a, b = train_test_split(X)\n"
        )
        self.assertEqual(rules(src), [])

    def test_pipelines_not_flagged(self):
        src = (
            "p = Pipeline([('s', StandardScaler()), ('m', Ridge())])\np.fit(X, y)\n"
            "q = make_pipeline(StandardScaler(), Ridge())\nq.fit(X, y)\n"
            "ct = ColumnTransformer([('s', StandardScaler(), cols)])\nct.fit_transform(X)\n"
            "preproc_scaler = make_column_transformer((StandardScaler(), cols))\npreproc_scaler.fit(X)\n"
            "scaler_pipe = make_pipeline(StandardScaler())\nscaler_pipe.fit(X)\n"
            "Pipeline([('s', StandardScaler())]).fit_transform(X)\n"
            "make_pipeline(StandardScaler()).fit(X)\n"
            "a, b = train_test_split(X)\n"
        )
        self.assertEqual(rules(src), [])

    def test_no_split_no_finding(self):
        self.assertEqual(rules("s = SimpleImputer()\ns.fit(X)\n"), [])

    def test_functions_are_separate_scopes(self):
        src = (
            "def f():\n    s = StandardScaler()\n    s.fit(X)\n\n"
            "def g():\n    a, b = train_test_split(X)\n\n"
            "class C:\n    def m(self):\n        self.scaler.fit(X)\n    def n(self):\n        train_test_split(X)\n"
        )
        self.assertEqual(rules(src), [])

    def test_split_in_function_does_not_cover_module_fit(self):
        src = "s = StandardScaler()\ns.fit(X)\ndef f():\n    train_test_split(X)\n"
        self.assertEqual(rules(src), [])

    def test_leak_inside_method(self):
        src = (
            "class C:\n    def run(self, X):\n        self.scaler.fit(X)\n"
            "        return train_test_split(X)\n"
        )
        self.assertEqual(rules(src), [("LEAK001", "HIGH")])

    def test_nested_function_is_own_scope(self):
        src = (
            "def outer():\n    train_test_split(X)\n    def inner():\n"
            "        StandardScaler().fit(X)\n    return inner\n"
        )
        self.assertEqual(rules(src), [])


class Leak002(unittest.TestCase):
    def test_high(self):
        self.assertEqual(rules("df['f'] = df.c.shift(-1)\n"), [("LEAK002", "HIGH")])

    def test_med_for_target_names(self):
        names = ["y", "Y", "target", "TARGET", "label", "y_train", "y_next", "target_5d", "ret_target",
                 "next_label", "label_h5", "df.target", "df.y_5", "df['y']", 'df["Target"]',
                 "df['fwd_target']", "df['label_1']", "df.loc[:, 'target']"]
        for lhs in names:
            self.assertEqual(rules(f"{lhs} = df.c.shift(-3)\n"), [("LEAK002", "MED")], lhs)

    def test_high_for_other_names(self):
        for lhs in ("x", "feat", "yy", "ylabel", "targets", "labels", "my_y", "df['next_close']",
                    "df.future", "xy_target_x"):
            self.assertEqual(rules(f"{lhs} = df.c.shift(-3)\n"), [("LEAK002", "HIGH")], lhs)

    def test_nested_expression_still_uses_assignment(self):
        self.assertEqual(rules("y = (df.c.shift(-5) / df.c) - 1\n"), [("LEAK002", "MED")])

    def test_walrus_target(self):
        self.assertEqual(rules("if (y := df.c.shift(-2)) is not None:\n    pass\n"), [("LEAK002", "MED")])

    def test_unassigned_is_high(self):
        self.assertEqual(rules("print(df.c.shift(-2))\n"), [("LEAK002", "HIGH")])

    def test_keyword_periods(self):
        self.assertEqual(rules("x = s.shift(periods=-2)\n"), [("LEAK002", "HIGH")])

    def test_positive_zero_and_variable_ok(self):
        self.assertEqual(rules("x = s.shift(1)\nz = s.shift(-k)\nw = s.shift(0)\nv = s.shift()\n"), [])


class Leak003(unittest.TestCase):
    def test_variants(self):
        for src in ("s.bfill()", "s.backfill()", "s.bfill(limit=2)", "s.fillna(method='bfill')",
                    "s.fillna(method='backfill')", "s.fillna(0, method='bfill')",
                    "df.groupby('g').x.bfill()"):
            self.assertEqual(rules(src + "\n"), [("LEAK003", "MED")], src)

    def test_no_false_positive(self):
        src = (
            "s.ffill()\ns.pad()\ns.fillna(0)\ns.fillna(method='ffill')\ns.fillna(method='pad')\n"
            "s.fillna(method=m)\ns.bfilled()\ns.bfill_all()\nbfill = 3\nbfill(s)\nx.method = 'bfill'\n"
            "other.fillna(value='bfill')\n"
        )
        self.assertEqual(rules(src), [])


class Leak004(unittest.TestCase):
    def test_any_argument_position(self):
        for src in ("s.rolling(5, center=True)", "s.rolling(5, 1, True)", "s.rolling(window=5, center=True)",
                    "s.rolling(center=True, window=5)", "s.rolling(5, min_periods=1, center=True)"):
            self.assertEqual(rules(src + ".mean()\n"), [("LEAK004", "HIGH")], src)

    def test_not_centered_ok(self):
        for src in ("s.rolling(5)", "s.rolling(5, center=False)", "s.rolling(5, 1, False)",
                    "s.rolling(5, center=flag)", "s.expanding(center=True)", "s.rolling(5, 1)"):
            self.assertEqual(rules(src + ".mean()\n"), [], src)


class Leak005(unittest.TestCase):
    def test_string_stat(self):
        for stat in ("mean", "std", "min", "max", "median", "rank"):
            src = f"df.groupby('g')['x'].transform('{stat}')\n"
            self.assertEqual(rules(src), [("LEAK005", "MED")], stat)

    def test_function_passed_directly(self):
        for fn in ("np.mean", "np.std", "np.min", "np.max", "np.median", "numpy.mean", "pd.Series.rank",
                   "statistics.median", "min", "max", "func='mean'"):
            arg = fn if fn.startswith("func=") else fn
            src = f"df.groupby('g').x.transform({arg})\n"
            self.assertEqual(rules(src), [("LEAK005", "MED")], fn)

    def test_chain_shapes(self):
        for src in ("df.groupby('g')['x'].transform('mean')", "df.groupby('g').x.transform('mean')",
                    "df.groupby(['a', 'b'])[['x']].transform('mean')", "s.groupby(g).transform('std')"):
            self.assertEqual(rules(src + "\n"), [("LEAK005", "MED")], src)

    def test_lambda_full_stat(self):
        for src in ("lambda s: (s - s.mean()) / s.std()", "lambda s: s / np.max(s)", "lambda s: s.rank()",
                    "lambda s: min(s)"):
            self.assertEqual(rules(f"df.groupby('g').x.transform({src})\n"), [("LEAK005", "MED")], src)

    def test_windowed_ok(self):
        for src in ("df.groupby('g')['x'].transform(lambda s: s.expanding().mean())",
                    "df.groupby('g')['x'].transform(lambda s: s.rolling(3).mean())",
                    "df.groupby('g')['x'].transform(lambda s: s.ewm(span=3).std())",
                    "df.groupby('g').rolling(3).x.transform('mean')",
                    "df.groupby('g').expanding().x.transform('mean')"):
            self.assertEqual(rules(src + "\n"), [], src)

    def test_rolling_and_expanding_alone_not_flagged(self):
        src = "df.groupby('g')['x'].rolling(3).mean()\ndf.groupby('g')['x'].expanding().max()\n"
        self.assertEqual(rules(src), [])

    def test_other_transform_ok(self):
        for src in ("df.groupby('g')['x'].transform('cumsum')", "df.x.transform('mean')",
                    "df.groupby('g').x.transform(np.cumsum)", "df.groupby('g').x.transform(self.mean)",
                    "df.groupby('g').x.transform(lambda s: s.diff())", "df.groupby('g').x.transform(f)",
                    "df.groupby('g').x.transform()", "df.groupby('g').x.transform(some.mean)"):
            self.assertEqual(rules(src + "\n"), [], src)


class Syntax(unittest.TestCase):
    def test_modern_python_does_not_crash(self):
        src = '''
import functools

@functools.cache
def deco(x):
    return x

async def fetch(df):
    async with ctx() as c:
        return [v async for v in c if (n := len(v)) > 1]

def handler(cmd, df):
    match cmd:
        case {"op": "go", "n": int(n)} if n > 0:
            df["y"] = df.c.shift(-3)
        case [first, *rest]:
            df["f"] = df.c.shift(-1)
        case Point(x=0) | None:
            pass
        case _:
            pass

    def inner(s):
        return {k: s.rolling(3, center=True).mean() for k in range(3)}

    if (m := df.c.bfill()) is not None:
        label = f"{df.c.shift(-2)!r:>{10}} {m}"
    try:
        pass
    except* ValueError:
        pass
    return lambda s: [i for i in s.groupby(0).transform("mean")]
'''
        found = sorted((f.rule, f.severity) for f in scan_source(src))
        self.assertEqual(found, [
            ("LEAK002", "HIGH"), ("LEAK002", "MED"), ("LEAK002", "MED"),
            ("LEAK003", "MED"), ("LEAK004", "HIGH"), ("LEAK005", "MED")])

    def test_bom_and_line_endings(self):
        fs = scan_source("\ufeffx = 1\r\ny = s.rolling(2, center=True).mean()\r\nz = 2\rw = s.bfill()\r")
        self.assertEqual([(f.rule, f.line) for f in fs], [("LEAK004", 2), ("LEAK003", 4)])

    def test_syntax_error_and_null_byte_raise_syntaxerror(self):
        for bad in ("def (:\n", "x = 1\x00\n"):
            with self.assertRaises(SyntaxError):
                scan_source(bad)

    def test_empty_source(self):
        self.assertEqual(scan_source(""), [])


def nb(*cells):
    return json.dumps({"nbformat": 4, "cells": [{"cell_type": t, "source": s} for t, s in cells]})


class Notebook(unittest.TestCase):
    def test_cell_and_line_numbers_and_magics(self):
        text = nb(
            ("markdown", "# title"),
            ("code", ["%matplotlib inline\n", "!pip install x\n", "import pandas as pd\n"]),
            ("code", ["s = StandardScaler()\n", "X = s.fit_transform(X)\n"]),
            ("code", "a, b = train_test_split(X)\ny = df.c.shift(-2)"),
        )
        findings, warnings = scan_notebook(text)
        self.assertEqual(warnings, [])
        self.assertEqual([(f.rule, f.cell, f.line) for f in findings], [("LEAK001", 3, 2), ("LEAK002", 4, 2)])

    def test_magic_inside_indented_block(self):
        text = nb(("code", "if True:\n    %time x = 1\n    y = s.bfill()\n"))
        findings, warnings = scan_notebook(text)
        self.assertEqual([(f.rule, f.line) for f in findings], [("LEAK003", 3)])

    def test_source_as_single_string_list_missing_or_empty(self):
        text = json.dumps({"cells": [
            {"cell_type": "code", "source": "x = s.bfill()\ny = 2"},
            {"cell_type": "code", "source": []},
            {"cell_type": "code", "source": ""},
            {"cell_type": "code"},
            {"cell_type": "code", "source": None},
            {"cell_type": "code", "source": 12},
            {"cell_type": "code", "source": ["z = s.rolling(2, center=True)", ".mean()"]},
            "not a cell",
            {"cell_type": "raw", "source": "s.bfill()"},
        ]})
        findings, warnings = scan_notebook(text)
        self.assertEqual([(f.rule, f.cell, f.line) for f in findings], [("LEAK003", 1, 1), ("LEAK004", 7, 1)])
        self.assertEqual(warnings, [])

    def test_empty_cells_list(self):
        self.assertEqual(scan_notebook(json.dumps({"cells": []})), ([], []))

    def test_unreadable_notebooks_raise(self):
        for bad in ("not json", "", "[]", "42", "null", json.dumps({"nbformat": 4}),
                    json.dumps({"worksheets": []}), json.dumps({"cells": "x"}),
                    json.dumps({"cells": {"a": 1}})):
            with self.assertRaises(NotebookError, msg=bad):
                scan_notebook(bad)

    def test_bad_cell_is_warning_not_fatal(self):
        findings, warnings = scan_notebook(nb(("code", "def (:\n"), ("code", "x = s.bfill()\n")))
        self.assertEqual([(f.rule, f.cell) for f in findings], [("LEAK003", 2)])
        self.assertEqual(len(warnings), 1)
        self.assertIn("cell 1", warnings[0])

    def test_modulo_at_start_of_continuation_line_is_a_warning(self):
        text = nb(("code", "x = (a\n     % b)\n"), ("code", "y = s.bfill()\n"))
        findings, warnings = scan_notebook(text)
        self.assertEqual([(f.rule, f.cell) for f in findings], [("LEAK003", 2)])
        self.assertEqual(len(warnings), 1)

    def test_repeated_future_imports_across_cells(self):
        text = nb(("code", "from __future__ import annotations\nx = s.bfill()\n"),
                  ("code", "from __future__ import annotations\ny = s.rolling(2, center=True)\n"))
        findings, warnings = scan_notebook(text)
        self.assertEqual([(f.rule, f.cell, f.line) for f in findings], [("LEAK003", 1, 2), ("LEAK004", 2, 2)])
        self.assertEqual(warnings, [])

    def test_cell_magic_skipped(self):
        self.assertEqual(scan_notebook(nb(("code", "%%bash\necho hi\ns.bfill()\n"))), ([], []))

    def test_bom(self):
        findings, _ = scan_notebook("\ufeff" + nb(("code", "x = s.bfill()")))
        self.assertEqual(len(findings), 1)


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(list(argv))
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class Cli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def write(self, name, text):
        p = self.tmp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return str(p)

    def test_exit_codes(self):
        med = self.write("med.py", "y = df.c.shift(-1)\n")
        high = self.write("high.py", "x = s.rolling(3, center=True).mean()\n")
        ok = self.write("ok.py", "x = 1\n")
        self.assertEqual(run_cli(ok)[0], 0)
        self.assertEqual(run_cli(high)[0], 1)
        self.assertEqual(run_cli(med)[0], 0)
        self.assertEqual(run_cli(med, "--fail-on", "med")[0], 1)
        self.assertEqual(run_cli(med, "--fail-on", "MED")[0], 1)
        self.assertEqual(run_cli(high, "--fail-on", "none")[0], 0)

    def test_usage_errors_exit_2(self):
        self.assertEqual(run_cli("does_not_exist.py")[0], 2)
        self.assertEqual(run_cli(self.write("notes.txt", "x"))[0], 2)
        self.assertEqual(run_cli()[0], 2)
        self.assertEqual(run_cli("x.py", "--fail-on", "bogus")[0], 2)
        self.assertEqual(run_cli("x.py", "--format", "xml")[0], 2)

    def test_examples(self):
        self.assertEqual(run_cli(str(ROOT / "examples" / "clean_pipeline.py"))[0], 0)
        code, out, _ = run_cli(str(ROOT / "examples" / "leaky_pipeline.py"))
        self.assertEqual(code, 1)
        self.assertIn("7 finding(s): 3 HIGH, 4 MED", out)

    def test_leaky_example_hits_all_rules_and_clean_is_clean(self):
        src = (ROOT / "examples" / "leaky_pipeline.py").read_text(encoding="utf-8")
        self.assertEqual({f.rule for f in scan_source(src)},
                         {"LEAK001", "LEAK002", "LEAK003", "LEAK004", "LEAK005"})
        self.assertEqual(scan_source((ROOT / "examples" / "clean_pipeline.py").read_text(encoding="utf-8")), [])

    def test_version_is_consistent(self):
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproject["project"]["version"], "1.0.0")
        self.assertEqual(leakscan.__version__, "1.0.0")
        code, out, _ = run_cli("--version")
        self.assertEqual((code, out.strip()), (0, "leakscan 1.0.0"))

    def test_paths_use_forward_slashes(self):
        f = self.write("sub/dir/a.py", "x = s.bfill()\n")
        for argv in ((f,), (str(self.tmp),), (f, "--format", "json")):
            code, out, _ = run_cli(*argv)
            self.assertEqual(code, 0)
            self.assertNotIn("\\", out.replace("\\n", "").replace('\\"', ""))
            self.assertIn("sub/dir/a.py", out)

    def test_json_shape(self):
        f = self.write("a.py", "x = s.bfill()\n")
        code, out, _ = run_cli(f, "--format", "json")
        data = json.loads(out)
        self.assertEqual(set(data), {"findings", "warnings", "errors"})
        self.assertEqual(data["findings"][0]["rule"], "LEAK003")
        self.assertIsNone(data["findings"][0]["cell"])

    def test_notebook_output_has_cell_and_line(self):
        f = self.write("n.ipynb", nb(("code", "x = 1"), ("code", "y = 1\nz = s.bfill()")))
        code, out, _ = run_cli(f)
        self.assertIn("cell 2, line 2", out)

    def test_malformed_inputs_give_clean_exit_2(self):
        cases = {
            "bad_json.ipynb": "{not json",
            "no_cells.ipynb": json.dumps({"nbformat": 4}),
            "empty.ipynb": "",
            "syntax.py": "def (:\n",
            "nul.py": "x = 1\x00\n",
        }
        for name, text in cases.items():
            code, out, err = run_cli(self.write(name, text))
            self.assertEqual(code, 2, name)
            self.assertNotIn("Traceback", out + err, name)
            self.assertIn(name, err)
            self.assertNotIn("No leaks found.", out, name)

    def test_undecodable_file_exit_2(self):
        p = self.tmp / "latin.py"
        p.write_bytes(b"x = '\xe9\xff'\n")
        code, out, err = run_cli(str(p))
        self.assertEqual(code, 2)
        self.assertNotIn("Traceback", err)

    def test_bad_file_does_not_hide_other_findings(self):
        self.write("bad.py", "def (:\n")
        self.write("good.py", "x = s.bfill()\n")
        code, out, err = run_cli(str(self.tmp))
        self.assertEqual(code, 2)
        self.assertIn("LEAK003", out)

    def test_bad_cell_only_warns(self):
        f = self.write("n.ipynb", nb(("code", "def (:"), ("code", "x = s.rolling(2, center=True)")))
        code, out, err = run_cli(f)
        self.assertEqual(code, 1)
        self.assertIn("warning", err)

    def test_duplicate_paths_scanned_once(self):
        f = self.write("a.py", "x = s.rolling(2, center=True)\n")
        code, out, _ = run_cli(f, f, str(self.tmp))
        self.assertEqual(out.count("LEAK004  rolling"), 1)

    def test_hidden_and_cache_dirs_skipped(self):
        self.write(".venv/lib/a.py", "x = s.rolling(2, center=True)\n")
        self.write("__pycache__/a.py", "x = s.rolling(2, center=True)\n")
        self.write("ok.py", "x = 1\n")
        self.assertEqual(run_cli(str(self.tmp))[0], 0)


if __name__ == "__main__":
    unittest.main()
