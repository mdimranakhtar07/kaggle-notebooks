"""
Spaceship Titanic (playground)
==============================
Similar structure to Titanic, but the passenger ID encodes group info.
PassengerId format: 'GGGG_PP' — GGGG = group (family), PP = position.
Group-level features turned out to matter a lot.
"""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Group"] = df["PassengerId"].str.split("_").str[0]
    df["GroupSize"] = df.groupby("Group")["Group"].transform("count")
    df["Deck"] = df["Cabin"].str[0].fillna("U")
    df["Side"] = df["Cabin"].str[-1].fillna("U")
    spend = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    for c in spend:
        df[c] = df[c].fillna(0)
    df["TotalSpend"] = df[spend].sum(axis=1)
    df["CryoSleep"] = df["CryoSleep"].fillna(False).astype(int)
    df["VIP"] = df["VIP"].fillna(False).astype(int)
    df["Age"] = df["Age"].fillna(df["Age"].median())
    return pd.get_dummies(df[["GroupSize", "Deck", "Side", "TotalSpend", "CryoSleep", "VIP", "Age"]],
                          columns=["Deck", "Side"], drop_first=True)


def main():
    df = pd.read_csv("data/train.csv")
    X = feature_engineer(df)
    y = df["Transported"].astype(int)
    clf = GradientBoostingClassifier(n_estimators=400, max_depth=3, random_state=0)
    print(f"cv_acc: {cross_val_score(clf, X, y, cv=5).mean():.4f}")


if __name__ == "__main__":
    main()
