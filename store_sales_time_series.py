"""
Store Sales — time-series forecasting
=====================================
Key lesson: time-based CV only. A random split leaks future info.
"""
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
import numpy as np


def add_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df["dow"] = df[date_col].dt.dayofweek
    df["month"] = df[date_col].dt.month
    df["day"] = df[date_col].dt.day
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    return df


def main():
    df = pd.read_csv("data/train.csv")
    df = add_time_features(df)
    df = df.sort_values("date")
    feat_cols = ["dow", "month", "day", "is_weekend", "onpromotion"]
    X = df[feat_cols].fillna(0).values
    y = df["sales"].values

    tscv = TimeSeriesSplit(n_splits=5)
    rmses = []
    for tr, te in tscv.split(X):
        m = GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=0)
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        rmses.append(np.sqrt(((pred - y[te]) ** 2).mean()))
    print(f"time-cv rmse: {np.mean(rmses):.2f}")


if __name__ == "__main__":
    main()
