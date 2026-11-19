"""Choose campaign contacts with a limited number of historical response lookups."""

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
RESPONSE = "RESPONSE+"
CONTACTS = 10
AUDIT_SIZE = 60
FIRST_LOOKUPS = 40
LOOKUP_BATCH = 8
TRAINING_ROUNDS = 3


def load_data():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [
            name for name in reader.fieldnames
            if name != RESPONSE and not name.endswith("X")
        ]
        records, responses = [], []
        for row in reader:
            records.append({name: row[name] for name in columns})
            responses.append(row[RESPONSE])
    features = pd.DataFrame(records, columns=columns).replace("?", np.nan)
    numeric = [name for name in columns if name[0].isupper()]
    symbolic = [name for name in columns if name not in numeric]
    features[numeric] = features[numeric].apply(pd.to_numeric)
    return features, responses, numeric, symbolic


def rank(model, features, candidates):
    scores = model.decision_function(features.iloc[candidates])
    return candidates[np.argsort(-scores, kind="stable")]


def print_shortlist(title, ranked, kids):
    print(f"\n{title}")
    print("Rank   Customer record   Kids at home")
    for position, index in enumerate(ranked[:CONTACTS], start=1):
        count = "unknown" if pd.isna(kids.iloc[index]) else str(int(kids.iloc[index]))
        print(f"{position:>4}   {index + 1:>15}   {count:>12}")


def main():
    features, past_responses, numeric, symbolic = load_data()
    looked_up = {}

    def look_up(indices):
        for index in indices:
            if index not in looked_up:
                value = past_responses[index]
                looked_up[index] = np.nan if value == "?" else int(value)
        return pd.Series({index: looked_up[index] for index in indices}).dropna()

    rng = np.random.default_rng(7)
    shuffled = rng.permutation(len(features))
    audit, pool = shuffled[:AUDIT_SIZE], shuffled[AUDIT_SIZE:]
    selected, pool = pool[:FIRST_LOOKUPS], pool[FIRST_LOOKUPS:]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(preprocess, LogisticRegression(max_iter=1000))

    for round_number in range(TRAINING_ROUNDS + 1):
        training = look_up(selected)
        ready = training.nunique() == 2
        if ready:
            model.fit(features.loc[training.index], training)
        if round_number == TRAINING_ROUNDS:
            break

        # Keep some random coverage and spend the rest on borderline predictions.
        random_sample = rng.choice(pool, LOOKUP_BATCH // 2, replace=False)
        remaining = pool[~np.isin(pool, random_sample)]
        if ready:
            margins = model.decision_function(features.iloc[remaining])
            borderline = remaining[np.argsort(np.abs(margins), kind="stable")[:LOOKUP_BATCH // 2]]
        else:
            borderline = rng.choice(remaining, LOOKUP_BATCH // 2, replace=False)
        batch = np.concatenate([random_sample, borderline])
        selected = np.concatenate([selected, batch])
        pool = pool[~np.isin(pool, batch)]

    if not ready:
        raise RuntimeError("The training lookup budget did not yield both response outcomes.")

    ranked = rank(model, features, pool)
    kids = features["KIDHOME"]
    families = ranked[kids.iloc[ranked].fillna(0).to_numpy() > 0]
    audit_ranked = rank(model, features, audit)
    audit_outcomes = look_up(audit_ranked)
    audit_top = audit_outcomes.loc[audit_outcomes.index.isin(audit_ranked[:CONTACTS])]

    print("Mail and phone campaign recommendations")
    print(f"Checked {len(looked_up)} of {len(features):,} past responses "
          f"({len(looked_up) / len(features):.1%}) using a fixed lookup budget.")
    print(f"Used {len(selected)} lookups to learn and {len(audit)} for an independent random check.")
    if not audit_top.empty:
        print(f"In that small check, {int(audit_top.sum())} of {len(audit_top)} "
              f"top-ranked records with a known outcome responded, versus "
              f"{int(audit_outcomes.sum())} of {len(audit_outcomes)} across the check.")
    print("Customer record numbers start at 1 on the first data row of the CSV.")
    print("Both lists rank customers whose past response was left unchecked.")
    print_shortlist("General campaign | Contact these customers first", ranked, kids)
    print_shortlist("Family campaign | Contact these customers with KIDHOME of 1 or more", families, kids)


if __name__ == "__main__":
    main()
