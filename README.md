# leakscan

**Catch tomorrow's data in today's features.**

leakscan checks Python files and Jupyter notebooks for five common data leakage patterns. It reads your code without running it and points to the exact line with a suggested fix.

**Python 3.11+** &nbsp; / &nbsp; **Zero runtime dependencies** &nbsp; / &nbsp; **MIT**

## Scan a project

From the repository root, replace `path/to/code` with a file or directory.

```sh
pip install .
leakscan path/to/code
```

Directories are scanned recursively for `.py` and `.ipynb` files.

## The leak is on line 13

In [the leaky example](examples/leaky_pipeline.py#L13), the scaler learns the mean and variance of **every** row. Splitting one line later cannot undo that. [The fix](examples/clean_pipeline.py) fits the scaler on training rows alone and reuses it on the test set.

```sh
leakscan examples/leaky_pipeline.py
```

```text
examples/leaky_pipeline.py:13  HIGH  LEAK001  .fit_transform() on a transformer before train_test_split in the same scope
    | X_scaled = scaler.fit_transform(X)
    fix: Split first with train_test_split, then fit on the training set only (or wrap the transformer in a Pipeline).
examples/leaky_pipeline.py:17  MED  LEAK002  negative shift assigned to a target-like variable (horizon target?)
    | df["target"] = df["close"].shift(-5)
    fix: Fine only if this builds the prediction target: drop the last k rows and never use it as a feature.
examples/leaky_pipeline.py:19  HIGH  LEAK002  negative shift: row receives values from the future
    | df["next_close"] = df["close"].shift(-1)
    fix: Use a positive shift for lagged features; a negative shift pulls future values into the row.
examples/leaky_pipeline.py:22  MED  LEAK003  .bfill() fills with later values
    | df["volume"] = df["volume"].bfill()
    fix: Use ffill() (or another causal fill) so only past values are propagated.
examples/leaky_pipeline.py:23  MED  LEAK003  fillna(method='bfill') fills with later values
    | df["open"] = df["open"].fillna(method="bfill")
    fix: Use ffill() (or another causal fill) so only past values are propagated.
examples/leaky_pipeline.py:26  HIGH  LEAK004  rolling(center=True) window includes future rows
    | df["ma"] = df["close"].rolling(20, center=True).mean()
    fix: Use center=False (trailing window) so each point only sees the past.
examples/leaky_pipeline.py:29  MED  LEAK005  groupby().transform() uses statistics over the whole group (past and future)
    | df["sector_mean"] = df.groupby("sector")["close"].transform("mean")
    fix: Compute group statistics on the training period only, or use expanding()/rolling() shifted by one.

7 finding(s): 3 HIGH, 4 MED
```

## Rules

| ID | Severity | Pattern | Why it leaks |
|---|---|---|---|
| LEAK001 | HIGH | Transformer `fit` or `fit_transform` before `train_test_split` | Test rows influence training features. |
| LEAK002 | HIGH / MED | Negative literal `shift` | A feature reads future rows. A forward label can be valid, so target-like names get MED. |
| LEAK003 | MED | `bfill`, `backfill` or backward `fillna` | A later observation fills an earlier gap. |
| LEAK004 | HIGH | `rolling(center=True)` | The window can extend past prediction time. |
| LEAK005 | MED | Full-group `transform` with mean, std, min, max, median or rank | Later rows can change earlier statistics or ranks. |

## Check the fix

```console
$ leakscan examples/clean_pipeline.py
No leaks found.
```

The leaky example exits with `1`. The clean example exits with `0`. By default, only HIGH findings fail the scan. Use `--fail-on med` to include MED findings or `--format json` for machine-readable output. Usage, read and parse errors return `2`.

## Limitations

- **No type resolution.** Rules match syntax and names. A group can be cross-sectional, a negative shift can build a legitimate target, and custom transformer names can escape detection.
- **No inter-file analysis.** The scanner does not follow imports or trace calls across files. LEAK001 checks source order within a scope and ignores control flow.
- **Notebook order matters.** Cells are read in file order. A continuation line beginning with the modulo operator `%` can be mistaken for IPython magic. The cell may be skipped with a warning.
- **A clean scan covers only these five patterns.** Review time-based joins, feature availability and validation splits separately.

## Watch the fix in 17 seconds

Watch which rows the scaler learns from. Before the fix, `fit` spans both sets. After the split, only training rows determine the mean and scale.

![Before and after LEAK001: fit the scaler on training rows only, then transform the test set](assets/demo.gif)
