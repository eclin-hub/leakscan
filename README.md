# leakscan

Static detection of temporal leakage (look-ahead bias, data leakage) in `.py` files and `.ipynb` notebooks. Standard library only, Python 3.11+.

```
pip install . && leakscan examples/leaky_pipeline.py
```

Output (exit code `1`):

```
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

`leakscan examples/clean_pipeline.py` prints `No leaks found.` and exits `0`.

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

## Rules

| ID | Severity | Pattern | Why it leaks |
|---|---|---|---|
| `LEAK001` | HIGH | `.fit()` / `.fit_transform()` on a scaler, imputer, encoder or vectorizer before `train_test_split` in the same scope. `Pipeline`, `make_pipeline` and `ColumnTransformer` are ignored. | Test-set statistics (mean, vocabulary, categories) shape the training features. |
| `LEAK002` | HIGH; MED if assigned to a target-like name | `.shift(-k)` with a positive integer literal `k`. Target-like names: `y`, `target`, `label`, `y_*`, `target_*`, `*_target`, `label_*`, `*_label` (case-insensitive), as a variable, `df["..."]` or `df.attr`. | Each row receives values from `k` steps in the future. Building the prediction target this way is normal; using it as a feature is a leak. |
| `LEAK003` | MED | `.bfill()`, `.backfill()`, `.fillna(method="bfill")`, `.fillna(method="backfill")` | Missing values are filled with later observations. |
| `LEAK004` | HIGH | `.rolling(..., center=True)` | The window includes rows after the current one. |
| `LEAK005` | MED | `.groupby(...).transform(...)` with `mean`, `std`, `min`, `max`, `median` or `rank` (string, numpy/builtin function, or a lambda calling one), without `rolling` / `expanding` / `ewm` | The group statistic is computed over the whole group, future rows included. |

## Tests

```
python -m unittest -v
```

## Limitations

- Static analysis without type resolution. leakscan does not know what an object is: it matches method names and syntax. It cannot tell whether a DataFrame is temporal, so `LEAK003` and `LEAK005` can fire on non-temporal data, and a leak behind an unrecognised name is missed.
- `LEAK001` recognises transformers by class name (`*Scaler`, `*Imputer`, `*Encoder`, `*Vectorizer`) or by a variable or attribute name containing `scaler`, `imputer`, `encoder` or `vectorizer`. Other transformers are not checked, and a model whose name contains one of these words (for example `encoder_model.fit`) can be flagged by mistake. It compares source positions within one function or module and ignores control flow; a fit and a split in different functions are not related.
- `LEAK002` only sees literal integers: `shift(-k)` with a variable `k` is ignored. The HIGH/MED split depends on the assigned name only.
- No inter-file analysis: imports, helper functions and calls into other modules are not followed.
- Other leakage causes (target encoding, feature selection on the full set, non-temporal cross-validation, joins on future data) are out of scope.
- Notebooks: cells are analysed as one namespace in file order, not execution order. Lines starting with `%` or `!` are replaced by `pass` and `%%` cells are skipped. A continuation line that starts with `%` (a modulo operator) is mistaken for a magic and the cell is skipped with a warning.
- No suppression comments and no configuration file.

## License

MIT
