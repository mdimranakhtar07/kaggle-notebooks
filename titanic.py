"""
Titanic - 0.80 on public LB
===========================

## What worked
- Family size feature
- Title extracted from Name (Mr, Mrs, Miss, Master, Rare)
- Fillna for Age grouped by (Pclass, Sex)
- RandomForest with light tuning

## What didn't
- Stacking classifiers (overfit, dropped LB by 0.01)
- Using Ticket / Cabin directly (too sparse)
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score


def title_from_name(name: str) -> str:
    for t in ["Mr", "Mrs", "Miss", "Master"]:
        if f" {t}." in name:
            return t
    return "Rare"


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Title"] = df["Name"].apply(title_from_name)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["Age"] = df.groupby(["Pclass", "Sex"])["Age"].transform(lambda s: s.fillna(s.median()))
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna("S")
    df["Sex"] = (df["Sex"] == "female").astype(int)
    return pd.get_dummies(df, columns=["Embarked", "Title", "Pclass"], drop_first=True)


def main():
    df = pd.read_csv("data/train.csv")
    X = feature_engineer(df).drop(columns=["Survived", "Name", "Ticket", "Cabin", "PassengerId"])
    y = df["Survived"]

    clf = RandomForestClassifier(n_estimators=500, max_depth=6, random_state=0)
    scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
    print(f"cv: {scores.mean():.4f} +/- {scores.std():.4f}")


if __name__ == "__main__":
    main()
