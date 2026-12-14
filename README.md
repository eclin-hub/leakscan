# leakscan

A single future price in a feature can turn a losing strategy into a profitable backtest.
leakscan scans Python ASTs in `.py` and `.ipynb` files without running your code. Python 3.11+, zero runtime dependencies.

<p align="center">
  <img src="assets/demo.gif" alt="leakscan demo" width="100%">
</p>

From the repository root, replace `path/to/code` with a file or directory.

```sh
pip install .
leakscan path/to/code
```

## Example

`leakscan examples/leaky_pipeline.py` exits with code 1.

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
| LEAK001 | HIGH | Transformer `fit` or `fit_transform` before `train_test_split` | Held-out rows influence training features. |
| LEAK002 | HIGH / MED | Negative literal `shift` | Future values enter the current row. A target-like name lowers severity to MED because a forward label may be intentional. |
| LEAK003 | MED | Backward fill via `bfill`, `backfill` or `fillna` | A later observation replaces an earlier missing value. |
| LEAK004 | HIGH | `rolling(center=True)` | A centered window can include future rows. |
| LEAK005 | MED | Full-group `transform` with mean, std, min, max, median or rank | Later rows can change earlier statistics or ranks. |

## Usage

```
leakscan <path...> [--format text|json] [--fail-on high|med|none] [--version]
```

Paths are files or directories. Directories are scanned recursively for `.py` and `.ipynb`; hidden directories, `__pycache__`, `node_modules`, `venv` and `site-packages` are skipped. Paths are printed with `/` on every platform. For notebooks, a finding shows the cell number (1-based position in the notebook, all cell types counted) and the line inside that cell. JSON output has the keys `findings`, `warnings` and `errors`.

| Exit code | Meaning |
|---|---|
| `0` | no finding at or above `--fail-on` (default `high`) |
| `1` | at least one finding at or above `--fail-on` |
| `2` | usage error, or a file that could not be read or parsed (reported on stderr) |

In a valid `.ipynb`, a cell that cannot be parsed is skipped with a warning on stderr and does not change the exit code. An unreadable `.py` (or a malformed notebook with invalid JSON or missing `cells`) exits `2`. When a scan finds both a leak and an unreadable file, exit code `2` takes precedence over `1`; findings from the readable files are still printed.

## Limitations

- No type resolution. Method names can match unrelated objects. A group may be purely cross-sectional. A clean scan does not establish that a backtest is causal.
- LEAK001 uses transformer names and source order within a single scope. It ignores control flow. LEAK002 misses computed offsets such as `shift(-k)`.
- No inter-file analysis. The scanner does not trace data through imports or helper calls.
- Notebook cells are read in file order. A continuation line starting with modulo `%` is mistaken for IPython magic and can cause the cell to be skipped with a warning.
