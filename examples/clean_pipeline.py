"""Leak-free counterpart of leaky_pipeline.py. Never executed, only parsed."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


def build(df: pd.DataFrame):
    # Lagged features only
    df["prev_close"] = df["close"].shift(1)
    df["volume"] = df["volume"].ffill()
    df["ma"] = df["close"].rolling(20).mean()
    df["sector_mean"] = df.groupby("sector")["close"].transform(
        lambda s: s.expanding().mean().shift(1)
    )

    X = df[["open", "prev_close", "volume", "ma", "sector_mean"]].dropna()
    y = df.loc[X.index, "close"]

    # Split first, then fit on the training part only
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = Pipeline([("scale", StandardScaler()), ("reg", Ridge())])
    model.fit(X_train, y_train)
    return X_train_scaled, X_test_scaled, model
