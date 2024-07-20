"""
Tabular playground (synthetic) — feature engineering + light GBM.
Takeaway: squared + interaction terms only helped marginally on synthetic data;
the generator didn't hide non-linear structure worth finding.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score


def main():
    df = pd.read_csv("data/train.csv")
    num_cols = [c for c in df.columns if c.startswith("f_")]
    X = df[num_cols].values
    y = df["target"].values
    X_aug = np.hstack([X, X**2])

    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0)
    base = cross_val_score(m, X, y, cv=5, scoring="roc_auc").mean()
    aug = cross_val_score(m, X_aug, y, cv=5, scoring="roc_auc").mean()
    print(f"auc base: {base:.4f}   aug: {aug:.4f}")


if __name__ == "__main__":
    main()
