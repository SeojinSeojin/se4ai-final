"""Rank customers for mail and phone outreach with a small response lookup budget."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
TRAIN_LIMIT = 100
CONTACT_COUNT = 20
AUDIT_BASELINE = 40


def load_customers():
    rows = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    responses = rows.pop(RESPONSE)
    features = rows.loc[:, ~rows.columns.str.endswith("X")].replace("?", np.nan)
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name not in numeric]
    features[numeric] = features[numeric].apply(pd.to_numeric)
    # Purchase and tenure goals are historical measurements available at scoring time.
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    family = (features["KIDHOME"] > 0) | (features["TEENHOME"] > 0)
    return features, preprocess, responses, family.to_numpy()


class ResponseLookups:
    """Reveal each historical response at most once and count every lookup."""

    def __init__(self, responses):
        self.responses = responses
        self.seen = {}

    def read(self, index):
        if index not in self.seen:
            value = self.responses.iloc[index]
            self.seen[index] = None if value == "?" else int(value)
        return self.seen[index]


def learn(features, preprocess, pool, lookups, rng):
    # Fit feature transformations without accessing any responses.
    design = preprocess.fit_transform(features.iloc[pool])
    model = LogisticRegression(max_iter=1000)
    remaining = rng.permutation(len(pool))
    labeled = []
    outcomes = []
    fitted = False

    while len(lookups.seen) < TRAIN_LIMIT and len(remaining):
        batch_size = min(10, TRAIN_LIMIT - len(lookups.seen), len(remaining))
        if fitted:
            # Spend half each batch on uncertain predictions and half on exploration.
            scores = model.predict_proba(design[remaining])[:, 1]
            uncertain = np.argsort(abs(scores - 0.5), kind="stable")[:batch_size // 2]
            explore = np.setdiff1d(np.arange(len(remaining)), uncertain)
            positions = np.r_[uncertain, explore[:batch_size - len(uncertain)]]
        else:
            positions = np.arange(batch_size)

        for item in remaining[positions]:
            outcome = lookups.read(pool[item])
            if outcome is not None:
                labeled.append(item)
                outcomes.append(outcome)
        remaining = np.delete(remaining, positions)
        if len(set(outcomes)) == 2:
            model.fit(design[labeled], outcomes)
            fitted = True

    if not fitted:
        raise ValueError("The training lookups need at least one yes and one no response.")
    return model.predict_proba(preprocess.transform(features))[:, 1]


def top_contacts(candidates, scores):
    return sorted(candidates, key=lambda index: (-scores[index], index))[:CONTACT_COUNT]


def response_summary(indices, lookups):
    known = [answer for index in indices if (answer := lookups.read(index)) is not None]
    if not known:
        return "no recorded outcomes"
    return f"{sum(known)}/{len(known)} responded ({np.mean(known):.0%})"


def main():
    features, preprocess, responses, family = load_customers()
    rng = np.random.default_rng(7)
    order = rng.permutation(len(features))
    audit, pool = np.split(order, [len(order) // 4])
    lookups = ResponseLookups(responses)
    scores = learn(features, preprocess, pool, lookups, rng)
    training_lookups = len(lookups.seen)

    print(f"Learned from {training_lookups} past response lookups across "
          f"{len(features):,} customer records.")
    print("Assuming 20 contacts per campaign. Kids at home includes teenagers.")
    print("Record numbers are 1-based data rows below the CSV header.")

    for heading, audit_group in [
        ("1. General campaign", audit),
        ("2. Family campaign", audit[family[audit]]),
    ]:
        audit_top = top_contacts(audit_group, scores)
        random_contacts = rng.choice(
            audit_group, size=min(AUDIT_BASELINE, len(audit_group)), replace=False
        )
        print(f"\n{heading}")
        print(f"  Historical check on separate records: "
              f"{response_summary(audit_top, lookups)} among top-ranked customers, "
              f"compared with {response_summary(random_contacts, lookups)} "
              f"in a random sample.")

    for heading, eligible in [
        ("General campaign", np.arange(len(features))),
        ("Family campaign", np.flatnonzero(family)),
    ]:
        candidates = [index for index in eligible if index not in lookups.seen]
        contacts = top_contacts(candidates, scores)
        print(f"\n{heading} contact list, in priority order "
              f"(out of {len(candidates):,} eligible records with responses unread):")
        print("  " + ", ".join(str(index + 1) for index in contacts))

    print(f"\nThe historical check used {len(lookups.seen) - training_lookups} "
          f"additional lookups, for {len(lookups.seen)} total.")
    print("These rankings predict response based on the previous campaign. "
          "The new family offer may get a different response.")


if __name__ == "__main__":
    main()
