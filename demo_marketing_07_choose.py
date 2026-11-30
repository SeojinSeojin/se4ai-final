"""Rank grocery campaign prospects with a limited response lookup budget."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RESPONSE = "RESPONSE+"
TRAINING_LOOKUPS = 64
AUDIT_LOOKUPS = 300
SHORTLIST_SIZE = 10
CONTACT_FRACTION = 0.10
SEED = 42


def response_model(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    return make_pipeline(preprocessing, LogisticRegression(C=0.1, max_iter=1000))


def learn_with_limited_lookups(features, pool, lookup, rng):
    # A random start gives both audiences a chance to contribute training data.
    queried = rng.choice(pool, size=24, replace=False)
    answers = lookup(queried)
    remaining = np.setdiff1d(pool, queried)
    model = response_model(features)

    while len(queried) < TRAINING_LOOKUPS:
        if answers.nunique() == 2:
            model.fit(features.loc[queried], answers)
            scores = model.decision_function(features.loc[remaining])
            # Ask about prospects near either proposed contact cutoff.
            family = features.loc[remaining, ["KIDHOME", "TEENHOME"]].gt(0).any(axis=1)
            general_cutoff = np.quantile(scores, 1 - CONTACT_FRACTION)
            family_cutoff = np.quantile(scores[family], 1 - CONTACT_FRACTION)
            general_order = np.argsort(np.abs(scores - general_cutoff), kind="stable")
            family_positions = np.flatnonzero(family)
            family_order = family_positions[
                np.argsort(np.abs(scores[family] - family_cutoff), kind="stable")
            ]
            family_batch = remaining[family_order[:4]]
            general_batch = remaining[general_order]
            general_batch = general_batch[~np.isin(general_batch, family_batch)][:4]
            batch = np.concatenate([family_batch, general_batch])
        else:
            batch = rng.choice(remaining, size=8, replace=False)
        queried = np.concatenate([queried, batch])
        answers = pd.concat([answers, lookup(batch)])
        remaining = np.setdiff1d(remaining, batch)

    model.fit(features.loc[queried], answers)
    return model, remaining


def report(heading, scores, audit_scores, audit_answers):
    ranked_audit = audit_scores.nlargest(int(np.ceil(len(audit_scores) * CONTACT_FRACTION)))
    top_answers = audit_answers.loc[ranked_audit.index]
    picks = scores.nlargest(SHORTLIST_SIZE)

    print(f"\n{heading}")
    print(
        f"In the historical check, {top_answers.sum()} of the {len(top_answers)} "
        f"highest-ranked customers responded ({top_answers.mean():.0%}). "
        f"Across the whole eligible group in that check, "
        f"{audit_answers.sum()} of {len(audit_answers)} responded ({audit_answers.mean():.0%})."
    )
    print(f"Start with these {len(picks)} of {len(scores):,} eligible prospects, in order.")
    print("CSV line numbers (header is line 1)  " + ", ".join(map(str, picks.index)))


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    data = pd.read_csv(path, na_values="?")
    data.index = pd.RangeIndex(2, len(data) + 2)

    # The numbered campaign fields describe past campaigns. Leave out the
    # aggregate because its timing relative to the response is undocumented.
    features = data.drop(columns=[RESPONSE, "ACCEPTEDCMPOVERALL"])
    features = features.loc[:, ~features.columns.str.endswith("X")].drop_duplicates()
    family = features[["KIDHOME", "TEENHOME"]].gt(0).any(axis=1)
    pool, audit = train_test_split(features.index.to_numpy(), test_size=AUDIT_LOOKUPS,
                                   random_state=SEED)

    def lookup(rows):
        return data.loc[rows, RESPONSE]

    model, remaining = learn_with_limited_lookups(
        features, pool, lookup, np.random.default_rng(SEED)
    )
    scores = pd.Series(model.decision_function(features.loc[remaining]), index=remaining)
    audit_scores = pd.Series(model.decision_function(features.loc[audit]), index=audit)
    audit_answers = lookup(audit)

    print("Campaign call and mail priorities")
    print(
        f"We used {TRAINING_LOOKUPS} of {len(features):,} past responses to build "
        f"the rankings and checked them against {len(audit)} additional records "
        f"({TRAINING_LOOKUPS + len(audit)} response lookups in this run)."
    )
    print(
        f"Matching profiles were listed once ({len(data) - len(features)} repeated rows). "
        "The shortlists use records whose response was left unread."
    )
    report("1. General campaign", scores, audit_scores, audit_answers)
    report(
        "2. Family campaign for households with children or teens at home",
        scores[family.loc[scores.index]],
        audit_scores[family.loc[audit_scores.index]],
        audit_answers[family.loc[audit_answers.index]],
    )
    print("\nThe family check uses responses to the past campaign as a guide for the new offer.")


if __name__ == "__main__":
    main()
