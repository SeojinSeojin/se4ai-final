"""Demonstrate how to prioritize limited outreach using past campaign responses."""

from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
CONTACT_SHARE = 0.10
EXAMPLES_PER_GROUP = 3
NEIGHBOR_COUNT = 5
# Use behavior available before the campaign being predicted.
PROFILE = {
    "RECENCY": "days since last purchase",
    "MNTTOTAL": "total recorded spending",
    "NUMWEBPURCHASES+": "web purchases",
    "NUMCATALOGPURCHASES+": "catalog purchases",
    "NUMSTOREPURCHASES+": "store purchases",
    "CUSTOMER_DAYS+": "days as a customer",
    "ACCEPTEDCMPOVERALL": "earlier offers accepted",
}


def customer_label(index):
    return f"CSV line {index + 2}"


def profile_summary(row):
    return ", ".join(
        f"{label} {'unknown' if pd.isna(row[column]) else format(row[column], ',g')}"
        for column, label in PROFILE.items()
    )


def explain_skip(row, transformed, typical, medians, model):
    log_odds = model.decision_function(transformed.reshape(1, -1))[0]
    contributions = (transformed - typical) * model.coef_[0]
    for feature_index in np.argsort(contributions)[:2]:
        column = list(PROFILE)[feature_index]
        contribution = contributions[feature_index]
        if contribution >= 0 or pd.isna(row[column]):
            continue
        change = 100 * (expit(log_odds - contribution) - expit(log_odds))
        print(
            f"    {PROFILE[column].capitalize()} was {row[column]:,g}; "
            f"the typical value was {medians[feature_index]:,g}. "
            f"This lowered the response estimate by {change:.1f} percentage points "
            "compared with using the typical value for this factor alone."
        )


def main():
    data = pd.read_csv(DATA, na_values="?").drop_duplicates()
    # The selected MOOT headers are uppercase numeric fields. RESPONSE+ is
    # the outcome to maximize. Ignore X fields and other unused columns.
    profiles = data[list(PROFILE)].apply(pd.to_numeric)
    responses = pd.to_numeric(data[RESPONSE]).dropna().astype(int)
    history, candidates = train_test_split(
        responses.index, test_size=0.25, random_state=42, stratify=responses
    )

    preprocess = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    history_vectors = preprocess.fit_transform(profiles.loc[history])
    candidate_vectors = preprocess.transform(profiles.loc[candidates])
    medians = preprocess.named_steps["simpleimputer"].statistics_
    typical = preprocess.named_steps["standardscaler"].transform(medians[None, :])[0]

    model = LogisticRegression(max_iter=1000)
    model.fit(history_vectors, responses.loc[history])
    scores = model.predict_proba(candidate_vectors)[:, 1]
    ranked = np.argsort(-scores, kind="stable")
    slots = ceil(CONTACT_SHARE * len(ranked))
    contact, skip = ranked[:slots], ranked[slots:]
    cutoff = scores[contact[-1]]

    neighbors = NearestNeighbors(n_neighbors=NEIGHBOR_COUNT).fit(history_vectors)
    example_ranks = np.linspace(0, slots - 1, EXAMPLES_PER_GROUP, dtype=int)
    contact_examples = contact[example_ranks]
    similar = neighbors.kneighbors(
        candidate_vectors[contact_examples], return_distance=False
    )
    actual = responses.loc[candidates].to_numpy()

    print("Who should get the next offer?")
    print(
        f"Example budget: contact {slots} of {len(candidates)} customers "
        f"(about {CONTACT_SHARE:.0%}), starting with those most likely to respond."
    )
    print(
        f"In this past campaign, {actual[contact].sum()} of those {slots} customers "
        f"responded ({actual[contact].mean():.1%}), compared with "
        f"{actual.mean():.1%} across the full group of {len(candidates)}."
    )
    print(
        "The ranking uses past shopping activity, time as a customer, and earlier "
        "offer acceptance. The data measures offer response. Future purchases, "
        "retention, and the added effect of a call or mailing are unmeasured here. "
        "Exact duplicate records were counted once. CSV line numbers identify records, "
        "with the header on line 1."
    )

    print("\nSkip for this mailing — examples just below the budget cutoff")
    for position in skip[:EXAMPLES_PER_GROUP]:
        index = candidates[position]
        print(
            f"  {customer_label(index)} — estimated response {scores[position]:.1%}. "
            f"The last available slot went to a customer estimated at {cutoff:.1%}."
        )
        explain_skip(profiles.loc[index], candidate_vectors[position], typical, medians, model)

    print("\nContact first — examples and their closest matches from the past campaign")
    print("Matches are based on the shopping and offer history shown below.")
    for position, matches in zip(contact_examples, similar):
        index = candidates[position]
        match_indices = history[matches]
        count = responses.loc[match_indices].sum()
        print(
            f"  {customer_label(index)} — estimated response {scores[position]:.1%}. "
            f"{count} of {len(matches)} similar customers responded."
        )
        print(f"    Customer profile: {profile_summary(profiles.loc[index])}")
        for match in match_indices:
            outcome = "responded" if responses.loc[match] else "did not respond"
            print(f"    {customer_label(match)} — {outcome}. {profile_summary(profiles.loc[match])}")


if __name__ == "__main__":
    main()
