# leakscan

**Catch data leakage before you train.** Scan Python files and Jupyter notebooks for look-ahead bias and train/test leakage. Get the line number, the reason and a suggested fix without running your code.

**Python 3.11+** · **Zero runtime dependencies** · [MIT](LICENSE) · [Five rules](#rules) · [Limitations](#limitations)

![Fitting on training values 10, 12, 14 and test value 100 gives a mean of 34. Fitting on training data alone gives 12.](assets/demo.gif)

The test value moves between 12 and 100. The correct training mean stays at **12**. [Static diagram](assets/scaler.png)

On [line 13 of the example](examples/leaky_pipeline.py#L13), the scaler learns from every row. Splitting one line later leaves the test set baked into your training features.

## Try it

```sh
git clone https://github.com/eclin-hub/leakscan.git
cd leakscan
pip install .
leakscan examples/leaky_pipeline.py
```

The first of seven findings points to the scaler.

```text
examples/leaky_pipeline.py:13  HIGH  LEAK001  .fit_transform() on a transformer before train_test_split in the same scope
    | X_scaled = scaler.fit_transform(X)
```

<details>
<summary>Full CLI output · 3 HIGH · 4 MED</summary>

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

</details>

## Fix the split

Split first. Fit on training rows, then reuse the same scaler on the test set.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

[Compare the corrected pipeline](examples/clean_pipeline.py) and run the scan again.

```console
$ leakscan examples/clean_pipeline.py
No leaks found.
```

## Scan your project

```sh
leakscan path/to/code
leakscan path/to/code --format json --fail-on med
```

Directories are scanned recursively for `.py` and `.ipynb` files. The default threshold is **HIGH**.

**CI example:** If `target = close.shift(-5)` is the only finding, leakscan reports `LEAK002 MED` and exits with `0`. Add `--fail-on med` and the same scan exits with `1`.

| Exit | Meaning |
|---|---|
| 0 | No findings at or above the threshold |
| 1 | At least one finding at or above the threshold |
| 2 | Usage, read or parse error |

## Rules

| ID | Severity | Pattern | Why it leaks |
|---|---|---|---|
| LEAK001 | HIGH | Transformer `fit` or `fit_transform` before `train_test_split` | Test rows influence training features. |
| LEAK002 | HIGH / MED | Negative literal `shift` | A feature reads future rows. A forward label can be valid, so target-like names get MED. |
| LEAK003 | MED | `bfill`, `backfill` or backward `fillna` | A later observation fills an earlier gap. |
| LEAK004 | HIGH | `rolling(center=True)` | The window can extend past prediction time. |
| LEAK005 | MED | Full-group `transform` with mean, std, min, max, median or rank | Later rows can change earlier statistics or ranks. |

**Why flag a forward label?** On [line 17](examples/leaky_pipeline.py#L17), `df["target"] = df["close"].shift(-5)` may be a valid label (**MED**). On [line 19](examples/leaky_pipeline.py#L19), `df["next_close"] = df["close"].shift(-1)` puts tomorrow’s close in today’s row (**HIGH**). LEAK002 uses the assigned name as a hint. It cannot verify how you use the column.

## Limitations

- **No type resolution.** Rules match syntax and names. A group can be cross-sectional, a negative shift can build a legitimate target, and custom transformer names can escape detection.
- **No inter-file analysis.** The scanner does not follow imports or trace calls across files. LEAK001 checks source order within a scope and ignores control flow.
- **Notebook order matters.** Cells are read in file order. A continuation line beginning with the modulo operator `%` can be mistaken for IPython magic. The cell may be skipped with a warning.
- **A clean scan covers only these five patterns.** Review time-based joins, feature availability and validation splits separately.
