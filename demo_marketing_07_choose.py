"""Build contact lists from a limited number of past campaign responses."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "RESPONSE+"
TRAINING_BUDGET = 120
CONTACT_COUNT = 20


def prepare_features(customers, pool):
    numeric = [name for name in customers if name[0].isupper()]
    symbolic = [name for name in customers if name not in numeric]
    preprocessor = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    preprocessor.fit(customers.iloc[pool])
    return preprocessor.transform(customers)


def learn_with_budget(features, pool, responses, rng):
    model = LogisticRegression(max_iter=1000)
    pending = rng.permutation(pool)
    labels = {}

    def look_up(customers):
        for customer in customers:
            labels[customer] = int(responses.iloc[customer])

    look_up(pending[:40])
    pending = pending[40:]
    while len(labels) < TRAINING_BUDGET:
        if len(set(labels.values())) < 2:
            batch = pending[:10]
        else:
            model.fit(features[list(labels)], list(labels.values()))
            scores = model.predict_proba(features[pending])[:, 1]
            # Learn about likely responders, borderline cases and a random sample.
            likely = np.argsort(-scores, kind="stable")[:4]
            remaining = np.setdiff1d(np.arange(len(pending)), likely)
            borderline = remaining[np.argsort(abs(scores[remaining] - 0.5), kind="stable")[:4]]
            remaining = np.setdiff1d(remaining, borderline)
            batch = pending[np.r_[likely, borderline, rng.choice(remaining, 2, replace=False)]]
        look_up(batch)
        pending = pending[~np.isin(pending, batch)]

    if len(set(labels.values())) < 2:
        raise ValueError("The response lookup budget did not uncover both response outcomes.")
    model.fit(features[list(labels)], list(labels.values()))
    return model.predict_proba(features)[:, 1], pending, len(labels)


def rank(customers, scores):
    return customers[np.lexsort((customers, -scores[customers]))]


def report(title, candidates, audit, scores, audit_responses):
    shortlist = rank(candidates, scores)[:CONTACT_COUNT]
    print(f"\n{title}")
    print(f"Contact these {len(shortlist)} customers first, in the order shown.")
    print("CSV row numbers (header is row 1): " + ", ".join(str(row + 2) for row in shortlist))

    # Use the same contact fraction in the audit to estimate performance at this cutoff.
    if len(shortlist) and len(audit):
        count = max(1, round(len(audit) * len(shortlist) / len(candidates)))
        top = rank(audit, scores)[:count]
        hits = int(audit_responses.loc[top].sum())
        overall_hits = int(audit_responses.loc[audit].sum())
        print(f"Past campaign check: {hits} of {count} top-ranked customers responded, "
              f"compared with {overall_hits} of {len(audit)} across this audit group.")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")
    rng = np.random.default_rng(42)
    known = np.flatnonzero(customers[TARGET].notna().to_numpy())
    audit = rng.permutation(known)[:round(0.20 * len(known))]
    pool = np.setdiff1d(known, audit)

    # Earlier campaign outcomes are excluded so the model can score a customer
    # from their profile and shopping activity without looking up other responses.
    predictors = [
        name for name in customers
        if name != TARGET and not name.endswith("X") and not name.startswith("ACCEPTEDCMP")
    ]
    features = prepare_features(customers[predictors], pool)
    scores, candidates, lookups = learn_with_budget(features, pool, customers[TARGET], rng)
    candidates = np.r_[candidates, np.flatnonzero(customers[TARGET].isna().to_numpy())]
    audit_responses = customers.loc[audit, TARGET]
    children_at_home = (customers[["KIDHOME", "TEENHOME"]] > 0).any(axis=1).to_numpy()

    print(f"Built the rankings using {lookups} past responses out of {len(known):,} available.")
    print(f"Used {len(audit)} additional responses only to check the rankings. "
          "The contact lists only include customers whose past response was never looked up.")
    report("General campaign", candidates, audit, scores, audit_responses)
    report("Family campaign (children or teenagers at home)",
           candidates[children_at_home[candidates]], audit[children_at_home[audit]],
           scores, audit_responses)
    print("\nBoth lists use past campaign response as the outcome. "
          "The family list uses the same ranking, restricted to eligible households.")


if __name__ == "__main__":
    main()
