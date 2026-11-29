"""Rank campaign prospects using a small sample of past response labels."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
LABEL_BUDGET = 80
SHORTLIST_SIZE = 20
SEED = 7


def make_model():
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    symbolic = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    transform = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("symbolic", symbolic, make_column_selector(dtype_exclude=np.number)),
    ])
    return make_pipeline(transform, LogisticRegression(C=0.1, max_iter=1000))


def print_shortlist(title, scores, eligible):
    ranked = scores.loc[eligible].sort_values(ascending=False, kind="stable")
    shortlist = ranked.head(SHORTLIST_SIZE)
    print(f"\n{title}")
    print(f"Top {len(shortlist)} of {len(ranked):,} eligible customers, highest ranked first.")
    print("CSV lines: " + ", ".join(str(index + 2) for index in shortlist.index))


def main():
    headers = pd.read_csv(DATA, nrows=0).columns
    features = [name for name in headers if not name.endswith(("+", "-", "X"))]
    X = pd.read_csv(
        DATA, usecols=features, na_values="?",
        dtype={name: float if name[0].isupper() else object for name in features},
    )
    family = X["KIDHOME"].gt(0)
    # Keep both audiences represented without consulting their response history.
    sampled, prospects = train_test_split(
        X.index.to_numpy(), train_size=LABEL_BUDGET, stratify=family,
        random_state=SEED,
    )
    sampled.sort()
    lines = set(sampled + 1)  # skiprows uses zero-based file lines, including the header.
    y = pd.read_csv(
        DATA, usecols=[RESPONSE], na_values="?",
        skiprows=lambda line: line != 0 and line not in lines,
    )[RESPONSE]
    y.index = sampled
    y = y.dropna()
    if set(y.unique()) != {0, 1}:
        raise ValueError("The sampled response history must contain both 0 and 1.")

    model = make_model()
    scores = pd.Series(model.fit(X.loc[y.index], y).predict_proba(X.loc[prospects])[:, 1],
                       index=prospects).sort_index()

    print(f"Past response lookups: {len(sampled)} of {len(X):,} "
          f"({len(sampled) / len(X):.1%}).")
    print(f"Training used {len(y)} recorded answers, including "
          f"{int(family.loc[y.index].sum())} customers with kids at home.")
    folds = min(5, int(y.value_counts().min()))
    if folds >= 2:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
        predictions = cross_val_predict(
            model, X.loc[y.index], y, cv=cv, method="predict_proba",
        )[:, 1]
        top = y.iloc[np.argsort(-predictions, kind="stable")[:len(y) // 4]]
        print(f"On the sampled history, {int(top.sum())} of the {len(top)} "
              f"highest-ranked customers responded, versus {int(y.sum())} "
              f"of {len(y)} overall. Each check held that customer's answer out of training.")
        print("The sample is small, so treat these rankings as a starting point.")

    print_shortlist("General campaign", scores, scores.index)
    print_shortlist("Family campaign (at least one child in KIDHOME)", scores,
                    scores.index[family.loc[scores.index]])
    print("\nCSV line 1 contains the column names. Both lists exclude customers "
          "whose past response was looked up. The lists can overlap.")


if __name__ == "__main__":
    main()
