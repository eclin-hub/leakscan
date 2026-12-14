"""Example with every leak pattern leakscan knows about. Never executed, only parsed."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def build(df: pd.DataFrame):
    X = df[["open", "close", "volume"]]

    # LEAK001: scaler fitted on all rows, then split
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test = train_test_split(X_scaled, test_size=0.2, shuffle=False)

    # LEAK002 (MED): horizon target
    df["target"] = df["close"].shift(-5)
    # LEAK002 (HIGH): future value used as a feature
    df["next_close"] = df["close"].shift(-1)

    # LEAK003
    df["volume"] = df["volume"].bfill()
    df["open"] = df["open"].fillna(method="bfill")

    # LEAK004
    df["ma"] = df["close"].rolling(20, center=True).mean()

    # LEAK005
    df["sector_mean"] = df.groupby("sector")["close"].transform("mean")

    return X_train, X_test
