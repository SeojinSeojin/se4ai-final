"""Rank customers for outreach with a limited budget of historical responses."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
TARGET = "RESPONSE+"
TRAIN_BUDGET = 120
CHECK_BUDGET = 100
SHORTLIST_SIZE = 10


class ResponseLookup:
    """Simulate a response lookup and count every source row consulted."""

    def __init__(self, records):
        self.records = records
        self.looked_up = {}

    def get(self, rows):
        for row in rows:
            if row not in self.looked_up:
                value = self.records[row][TARGET]
                self.looked_up[row] = None if value in {"?", ""} else int(value)
        return [self.looked_up[row] for row in rows]


def train(features, pool, responses, rng):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    preprocessing = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categories", make_pipeline(
            SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
        ), symbolic),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    remaining = rng.permutation(pool)
    selected = remaining[:40]
    remaining = remaining[40:]
    training_rows = []
    labels = []
    while True:
        for row, label in zip(selected, responses.get(selected)):
            if label is not None:
                training_rows.append(row)
                labels.append(label)

        can_fit = len(set(labels)) == 2
        if can_fit:
            model.fit(features.iloc[training_rows], labels)

        batch_size = min(10, TRAIN_BUDGET - len(responses.looked_up), len(remaining))
        if batch_size == 0:
            if not can_fit:
                raise ValueError("The training lookups did not find both response outcomes.")
            return model, remaining

        # Keep a random component while spending half of each batch on cases
        # the current model finds hardest to classify.
        if can_fit:
            probabilities = model.predict_proba(features.iloc[remaining])[:, 1]
            uncertain = np.argsort(np.abs(probabilities - 0.5), kind="stable")[:batch_size // 2]
        else:
            uncertain = np.array([], dtype=int)
        other = np.setdiff1d(np.arange(len(remaining)), uncertain)
        exploratory = rng.choice(other, batch_size - len(uncertain), replace=False)
        positions = np.concatenate((uncertain, exploratory))
        selected = remaining[positions]
        remaining = np.delete(remaining, positions)


def print_check(model, features, rows, labels):
    known = np.array([label is not None for label in labels])
    if not known.any():
        print("No known responses were available in the separate check sample.")
        return
    outcomes = np.array([label for label in labels if label is not None])
    scores = model.predict_proba(features.iloc[rows[known]])[:, 1]
    top = np.argsort(-scores, kind="stable")[:max(1, len(outcomes) // 5)]
    print(f"In the separate random check, {outcomes[top].sum()} of the {len(top)} "
          f"highest-ranked customers responded. Across the whole check, "
          f"{outcomes.sum()} of {len(outcomes)} responded.")


def print_shortlist(heading, rows, scores, family=False):
    print(f"\n{heading} ({len(rows):,} eligible customers)")
    if family:
        print("Includes households with at least one child or teenager recorded at home.")
    print(f"Up to {SHORTLIST_SIZE} suggested contacts, in priority order.")
    for rank, position in enumerate(np.argsort(-scores, kind="stable")[:SHORTLIST_SIZE], 1):
        # The source has no customer ID. Row 1 is the CSV header.
        print(f"  {rank:2}. CSV row {rows[position] + 2:4}")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        names = [name for name in reader.fieldnames if name != TARGET and not name.endswith("X")]
        records = list(reader)

    features = pd.DataFrame.from_records(records, columns=names).replace({"?": np.nan, "": np.nan})
    for name in names:
        if name[0].isupper():
            features[name] = pd.to_numeric(features[name])

    rng = np.random.default_rng(42)
    shuffled = rng.permutation(len(features))
    check_rows, pool = shuffled[:CHECK_BUDGET], shuffled[CHECK_BUDGET:]
    responses = ResponseLookup(records)
    model, candidates = train(features, pool, responses, rng)
    training_lookups = len(responses.looked_up)
    check_labels = responses.get(check_rows)

    print("Customer outreach priorities for Sam")
    print(f"Looked up {len(responses.looked_up):,} of {len(features):,} past responses "
          f"({len(responses.looked_up) / len(features):.1%}). "
          f"Used {training_lookups} lookups for training and {len(check_rows)} for a separate check.")
    print_check(model, features, check_rows, check_labels)
    print("Both lists rank customers whose past responses were left unopened. "
          "CSV row numbers include the header as row 1.")

    scores = model.predict_proba(features.iloc[candidates])[:, 1]
    print_shortlist("General campaign", candidates, scores)
    family = features.iloc[candidates][["KIDHOME", "TEENHOME"]].gt(0).any(axis=1).to_numpy()
    print_shortlist("Family campaign", candidates[family], scores[family], family=True)


if __name__ == "__main__":
    main()
