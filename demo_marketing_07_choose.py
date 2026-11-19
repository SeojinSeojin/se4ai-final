"""Rank grocery campaign contacts with a fixed budget for past-response lookups."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
SEED_SIZE = 40
BATCH_SIZE = 20
TRAIN_BUDGET = 100
CHECK_BUDGET = 100
SHORTLIST_SIZE = 20


def make_model():
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include=np.number)),
        ("symbolic", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")),
         make_column_selector(dtype_exclude=np.number)),
    ])
    return make_pipeline(preprocessing, LogisticRegression(max_iter=1000))


def rank(model, features, rows):
    scores = model.predict_proba(features.loc[rows])[:, 1]
    return rows[np.argsort(-scores, kind="stable")]


def print_shortlist(title, model, features, rows):
    selected = rank(model, features, rows)[:SHORTLIST_SIZE] if len(rows) else []
    print(f"\n{title}")
    if len(selected):
        print(f"Contact these {len(selected)} customers first, in the order shown:")
        print(", ".join(str(row) for row in selected))
    else:
        print("No eligible customers.")


def main():
    records = pd.read_csv(DATA, dtype=str, na_values=["?"])
    # The file has no customer ID. Use CSV line numbers, counting its header as 1.
    records.index = np.arange(2, len(records) + 2)
    past_response = records.pop(RESPONSE)
    features = records.loc[:, ~records.columns.str.endswith("X")].copy()
    for name in features.columns:
        if name[0].isupper():
            features[name] = pd.to_numeric(features[name])

    # The CSV serves as a simulated lookup service. Only requested labels are used.
    def look_up(rows):
        return pd.to_numeric(past_response.loc[rows])

    rng = np.random.default_rng(7)
    shuffled = rng.permutation(features.index)
    check_rows = shuffled[:CHECK_BUDGET]
    seed_end = CHECK_BUDGET + SEED_SIZE
    queried = shuffled[CHECK_BUDGET:seed_end]
    pool = shuffled[seed_end:]
    labels = look_up(queried)
    model = make_model()

    while len(queried) < TRAIN_BUDGET:
        # Mix uncertain cases with random cases to keep exploring the customer base.
        draws = rng.permutation(pool)
        batch_size = min(BATCH_SIZE, TRAIN_BUDGET - len(queried))
        if labels.nunique() == 2:
            model.fit(features.loc[labels.dropna().index], labels.dropna())
            random_rows = draws[:batch_size // 2]
            candidates = draws[batch_size // 2:]
            scores = model.predict_proba(features.loc[candidates])[:, 1]
            uncertain = np.argsort(np.abs(scores - 0.5), kind="stable")
            batch = np.concatenate((random_rows, candidates[uncertain[:batch_size - len(random_rows)]]))
        else:
            batch = draws[:batch_size]
        labels = pd.concat([labels, look_up(batch)])
        queried = np.concatenate((queried, batch))
        pool = pool[~np.isin(pool, batch)]

    model.fit(features.loc[labels.dropna().index], labels.dropna())

    print("Who should get the next mailing or call?")
    print(f"We looked up {len(queried)} past responses to learn the ranking and "
          f"{len(check_rows)} more to check it, out of {len(records):,} customers.")
    print(f"That uses {(len(queried) + len(check_rows)) / len(records):.1%} of the past responses.")
    print("The numbers below are lines in the CSV, with the header on line 1.")

    print_shortlist("General campaign", model, features, pool)

    children_at_home = features[["KIDHOME", "TEENHOME"]].gt(0).any(axis=1)
    family_pool = pool[children_at_home.loc[pool].to_numpy()]
    print_shortlist("Family campaign (children or teens at home)", model, features, family_pool)

    checked = look_up(check_rows).dropna()
    print("\nHow the ranking did on a separate random sample")
    for name, sample in [
        ("General campaign", checked),
        ("Family households", checked.loc[children_at_home]),
    ]:
        if sample.empty:
            continue
        top_count = max(1, len(sample) // 5)
        top = rank(model, features, sample.index.to_numpy())[:top_count]
        print(f"{name}: {int(sample.loc[top].sum())} of the top {top_count} responded, "
              f"compared with {int(sample.sum())} of {len(sample)} across the sample.")
    print("These checks use past campaign results. The new family offer may draw a different response.")


if __name__ == "__main__":
    main()
