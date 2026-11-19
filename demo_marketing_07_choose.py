"""Build campaign shortlists with a fixed budget for past-response lookups."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RESPONSE = "RESPONSE+"
AUDIT_SIZE = 80
START_SIZE = 40
BATCH_SIZE = 10
TRAIN_BUDGET = 80
SHORTLIST_SIZE = 20


def make_model(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    return make_pipeline(preprocess, LogisticRegression(max_iter=1000))


def look_up_responses(data, rows):
    return pd.to_numeric(data.loc[rows, RESPONSE], errors="coerce").dropna()


def print_shortlist(title, ranked, family, family_only=False):
    candidates = ranked[family.loc[ranked.index]] if family_only else ranked
    print(f"\n{title} ({len(candidates):,} eligible customers)")
    print("Customer CSV lines, highest response score first:")
    print(", ".join(str(row + 2) for row in candidates.head(SHORTLIST_SIZE).index)
          or "No eligible customers.")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    data = pd.read_csv(path, na_values="?")
    # MOOT goals and ignored columns stay out of the predictors.
    features = data.loc[:, [name for name in data if not name.endswith(("+", "-", "X"))]]
    family = data["KIDHOME"].gt(0) | data["TEENHOME"].gt(0)
    rng = np.random.default_rng(7)
    order = rng.permutation(data.index)
    audit_rows = order[:AUDIT_SIZE]
    training_rows = order[AUDIT_SIZE:AUDIT_SIZE + START_SIZE]
    pool = order[AUDIT_SIZE + START_SIZE:]
    training = look_up_responses(data, training_rows)
    looked_up = len(training_rows)
    model = make_model(features)

    while looked_up < TRAIN_BUDGET:
        # Query uncertain examples plus a random sample to keep exploring.
        if training.nunique() == 2:
            model.fit(features.loc[training.index], training)
            scores = model.predict_proba(features.loc[pool])[:, 1]
            uncertain = np.argsort(np.abs(scores - 0.5), kind="stable")[:BATCH_SIZE // 2]
        else:
            uncertain = np.array([], dtype=int)
        remaining = np.setdiff1d(np.arange(len(pool)), uncertain)
        random = rng.choice(remaining, BATCH_SIZE - len(uncertain), replace=False)
        selected = np.concatenate([uncertain, random])
        training = pd.concat([training, look_up_responses(data, pool[selected])])
        looked_up += len(selected)
        pool = np.delete(pool, selected)

    print(f"Past responses looked up for training: {looked_up:,} of {len(data):,}.")
    if training.nunique() < 2:
        print("The training sample needs both responders and nonresponders to rank customers.")
        return
    model.fit(features.loc[training.index], training)
    audit = look_up_responses(data, audit_rows)
    print(f"Past responses looked up for an independent check: {len(audit_rows):,}.")
    print(f"Total lookup budget used: {looked_up + len(audit_rows):,} of {len(data):,}.")
    if audit.nunique() == 2:
        scores = model.predict_proba(features.loc[audit.index])[:, 1]
        top = np.argsort(-scores, kind="stable")[:10]
        print(f"Independent check: {int(audit.iloc[top].sum())} of the "
              f"{len(top)} highest-ranked customers responded, compared with "
              f"{int(audit.sum())} of {len(audit)} across the check sample.")
    else:
        print("Too few observed response types in the independent check to measure ranking quality.")

    ranked = pd.Series(model.predict_proba(features.loc[pool])[:, 1], index=pool)
    ranked = ranked.sort_values(ascending=False, kind="stable")
    print(f"Each list shows up to {SHORTLIST_SIZE} customers whose past response "
          "was outside the lookup budget. The CSV header is line 1.")
    print_shortlist("General campaign", ranked, family)
    print_shortlist("Family campaign for households with a child or teen at home",
                    ranked, family, family_only=True)


if __name__ == "__main__":
    main()
