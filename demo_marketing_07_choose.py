"""Rank campaign contacts with a small budget for looking up past responses."""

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
LOOKUP_BUDGET = 80
INITIAL_LOOKUPS = 32
BATCH_SIZE = 8
SHORTLIST_SIZE = 10


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        # Use MOOT input columns. The campaign total is redundant with the
        # individual past campaigns and its timing is less explicit.
        columns = [
            name for name in reader.fieldnames
            if not name.endswith(("+", "-", "X")) and name != "ACCEPTEDCMPOVERALL"
        ]
        profiles = []
        response_cells = {}
        for line, row in enumerate(reader, start=2):
            profiles.append({name: row[name] for name in columns})
            response_cells[line] = row[TARGET]

    features = pd.DataFrame(profiles, index=response_cells.keys())
    features = features.replace("?", np.nan)
    numeric = [name for name in columns if name[0].isupper()]
    symbolic = [name for name in columns if name[0].islower()]
    for name in numeric:
        features[name] = pd.to_numeric(features[name])

    def lookup(line):
        # The CSV stores outcomes beside profiles. Only this function
        # interprets a response cell, simulating a paid lookup.
        value = response_cells[line]
        return float(value) if value not in ("?", "") else np.nan

    return features, numeric, symbolic, lookup


def response_scores(features, numeric, symbolic, lookup):
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(preprocess, LogisticRegression(max_iter=1000))
    rng = np.random.default_rng(7)
    remaining = rng.permutation(features.index)
    labels = {}
    looked_up = 0
    scores = None

    while looked_up < LOOKUP_BUDGET and len(remaining):
        size = INITIAL_LOOKUPS if looked_up == 0 else BATCH_SIZE
        size = min(size, LOOKUP_BUDGET - looked_up, len(remaining))
        if scores is None:
            selected = remaining[:size]
        else:
            # Keep part of every batch random so the model can learn about
            # customers it currently scores with high confidence.
            exploration = min(2, size)
            uncertain = (scores - 0.5).abs().nsmallest(size - exploration).index
            other = remaining[~np.isin(remaining, uncertain)]
            selected = np.concatenate([uncertain.to_numpy(), rng.choice(
                other, size=exploration, replace=False,
            )])
        for line in selected:
            label = lookup(line)
            if np.isfinite(label):
                labels[line] = label
        looked_up += len(selected)
        remaining = remaining[~np.isin(remaining, selected)]

        if len(set(labels.values())) == 2 and len(remaining):
            model.fit(features.loc[list(labels)], list(labels.values()))
            scores = pd.Series(
                model.predict_proba(features.loc[remaining])[:, 1], index=remaining
            )

    if scores is None or not len(remaining):
        return pd.Series(dtype=float), looked_up, len(labels)
    return scores.sort_values(ascending=False, kind="stable"), looked_up, len(labels)


def print_shortlist(heading, ranking, features):
    print(f"\n{heading}")
    if ranking.empty:
        print("There are no ranked candidates for this campaign.")
        return
    print(f"Start with these {min(SHORTLIST_SIZE, len(ranking))} of {len(ranking):,} candidates, in contact order.")
    print(f"{'Rank':>4}  {'CSV line':>8}  {'Children at home':>16}  {'Teens at home':>13}")
    households = features.loc[ranking.head(SHORTLIST_SIZE).index, ["KIDHOME", "TEENHOME"]]
    for rank, (line, children, teens) in enumerate(households.itertuples(), start=1):
        child_count = "unknown" if pd.isna(children) else str(int(children))
        teen_count = "unknown" if pd.isna(teens) else str(int(teens))
        print(f"{rank:>4}  {line:>8}  {child_count:>16}  {teen_count:>13}")


def main():
    features, numeric, symbolic, lookup = load_customers()
    ranking, looked_up, usable = response_scores(features, numeric, symbolic, lookup)
    print("Campaign contact priorities")
    print(f"Looked up {looked_up:,} of {len(features):,} past responses "
          f"({looked_up / len(features):.1%} of customer records).")
    if usable < looked_up:
        print(f"{usable:,} lookups had a recorded result.")
    if ranking.empty:
        print("A shortlist requires examples of both past outcomes and customers left to rank.")
    print("The lists rank customers whose past response was left unread.")
    print("CSV line numbers identify customers because the file has no customer ID. The header is line 1.")

    print_shortlist("1. General campaign", ranking, features)
    family = features["KIDHOME"].gt(0) | features["TEENHOME"].gt(0)
    print_shortlist("2. Family campaign for households with children or teens at home",
                    ranking[family.loc[ranking.index]], features)
    print("\nThe ordering uses the previous campaign as a guide. "
          "Response rates for the new offers are still unknown.")


if __name__ == "__main__":
    main()
