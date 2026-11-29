"""Build two outreach shortlists from a limited number of response lookups."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RESPONSE = "RESPONSE+"
AUDIT_SIZE = 220
LEARNING_BUDGET = 100
SEED_SIZE = 40
BATCH_SIZE = 10
SHORTLIST_SIZE = 10


def response_model(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    return make_pipeline(preprocess, LogisticRegression(max_iter=1000))


def rank(rows, scores):
    """Prefer higher scores, using the original record order to break ties."""
    return rows[np.lexsort((rows, -scores[rows]))]


def shortlist(title, rows, scores):
    chosen = rank(rows, scores)[:SHORTLIST_SIZE]
    print(f"\n{title}")
    print(f"First {len(chosen)} customers to contact, in priority order.")
    for position, index in enumerate(chosen, start=1):
        print(f"  {position:2}. CSV record {index + 1}")


def audit_summary(label, rows, responses, scores):
    top = rank(rows, scores)[:max(1, int(np.ceil(len(rows) / 10)))]
    print(f"  {label} ranked in the top tenth — {responses.loc[top].sum():.0f}/{len(top)} responded.")
    print(f"  {label} across the full sample — {responses.loc[rows].sum():.0f}/{len(rows)} responded.")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    data = pd.read_csv(path, na_values="?")
    features = data.drop(columns=[name for name in data if name.endswith(("+", "-", "X"))])
    # Purchase and tenure fields marked as goals stay out with the response.
    for name in features:
        if name[0].isupper():
            features[name] = pd.to_numeric(features[name], errors="coerce")

    # Reserve the audit sample before any response is looked up.
    rng = np.random.default_rng(7)
    order = rng.permutation(len(data))
    audit = order[:AUDIT_SIZE]
    pool = order[AUDIT_SIZE:].copy()
    queried = []
    training_rows = []
    labels = []
    looked_up = 0

    def lookup(rows):
        nonlocal looked_up
        looked_up += len(rows)
        return data.loc[rows, RESPONSE]

    model = response_model(features)
    scores = np.zeros(len(data))
    while len(queried) < LEARNING_BUDGET:
        size = min(BATCH_SIZE, LEARNING_BUDGET - len(queried))
        if len(queried) < SEED_SIZE or len(set(labels)) < 2:
            batch = pool[:size]
        else:
            # Ask about cases the current model finds hardest to classify.
            batch = pool[np.argsort(abs(scores[pool] - 0.5), kind="stable")[:size]]
        observed = lookup(batch).dropna()
        queried.extend(batch.tolist())
        labels.extend(observed.tolist())
        pool = pool[~np.isin(pool, batch)]

        # Keep labels aligned even if a queried record has a missing response.
        training_rows.extend(observed.index.tolist())
        if len(set(labels)) >= 2:
            model.fit(features.loc[training_rows], labels)
            scores = model.predict_proba(features)[:, 1]

    if len(set(labels)) < 2:
        raise ValueError("The learning sample needs both responders and nonresponders.")

    family = data["KIDHOME"].gt(0) | data["TEENHOME"].gt(0)
    print("Outreach priorities based on past campaign response")
    print(f"Looked up {len(queried)} of {len(data):,} past responses to train the ranking.")
    print("For the family campaign, children and teenagers both count as kids at home.")
    print("CSV record numbers count data records starting at 1 after the header.")
    print("Shortlists draw from customers whose past response was never looked up.")
    print("The same customer can appear in both shortlists.")

    audit_responses = lookup(audit).dropna()
    shortlist("1. General campaign", pool, scores)
    shortlist("2. Family campaign", pool[family.loc[pool].to_numpy()], scores)

    print(f"\nChecked the ranking on {len(audit_responses)} known responses from a separate"
          f" random sample of {len(audit)} customers.")
    audit_summary("All households", audit_responses.index.to_numpy(), audit_responses, scores)
    family_audit = audit_responses.index[family.loc[audit_responses.index]].to_numpy()
    audit_summary("Households with kids", family_audit, audit_responses, scores)
    print(f"Total past response lookups for this run, including the check: {looked_up}.")
    print("These rankings estimate who is likely to respond based on past behavior.")
    print("The data does not measure whether contacting someone causes a purchase or"
          " helps retain them.")


if __name__ == "__main__":
    main()
