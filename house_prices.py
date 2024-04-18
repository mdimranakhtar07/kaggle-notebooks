"""
House Prices: Advanced Regression
=================================
RMSE on log(SalePrice) — log transform is the standard move here.

Feature engineering:
- TotalSF = 1stFlrSF + 2ndFlrSF + TotalBsmtSF
- Age = YrSold - YearBuilt
- Has_garage / has_fireplace booleans
- Ordinal encoding for quality features (Ex=5, Gd=4, TA=3, Fa=2, Po=1)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score


QUALITY_MAP = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "NA": 0}
QUALITY_COLS = ["ExterQual", "KitchenQual", "BsmtQual", "GarageQual"]


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalSF"] = df["1stFlrSF"].fillna(0) + df["2ndFlrSF"].fillna(0) + df["TotalBsmtSF"].fillna(0)
    df["Age"] = df["YrSold"] - df["YearBuilt"]
    df["HasGarage"] = (df.get("GarageArea", 0) > 0).astype(int)
    df["HasFireplace"] = (df.get("Fireplaces", 0) > 0).astype(int)
    for c in QUALITY_COLS:
        df[c] = df[c].fillna("NA").map(QUALITY_MAP)
    return df


def main():
    df = pd.read_csv("data/train.csv")
    df = feature_engineer(df)
    cols = ["TotalSF", "GrLivArea", "OverallQual", "Age", "GarageArea", "HasFireplace"] + QUALITY_COLS
    X = df[cols].fillna(0)
    y = np.log1p(df["SalePrice"])

    gbr = GradientBoostingRegressor(n_estimators=500, max_depth=4, random_state=0)
    rmse = -cross_val_score(gbr, X, y, cv=5, scoring="neg_root_mean_squared_error").mean()
    print(f"cv rmse (log): {rmse:.4f}")


if __name__ == "__main__":
    main()
