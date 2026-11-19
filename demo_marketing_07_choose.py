"""Choose who to contact using a small sample of past campaign responses."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_06_justify import FEATURES

LOOKUP_BUDGET = 64
CONTACT_BUDGET = 10


def rank_customers(customers):
    # Use the same shopping and campaign clues as the prior outreach demo.
    channels = ["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]
    profiles = customers.assign(
        PURCHASES=customers[channels].sum(axis=1, min_count=len(channels))
    )[list(FEATURES) + ["KIDHOME", "TEENHOME"]]
    remaining = np.random.default_rng(42).permutation(profiles.index)
    answers = {}
    model = None

    while len(answers) < LOOKUP_BUDGET and len(remaining):
        if model is None:
            batch = remaining[:24 if not answers else 8]
        else:
            chances = model.predict_proba(profiles.loc[remaining])[:, 1]
            batch = remaining[np.argsort(abs(chances - 0.5), kind="stable")[:8]]
        batch = batch[:LOOKUP_BUDGET - len(answers)]
        for line in batch:
            answers[line] = customers.at[line, "RESPONSE"]
        remaining = remaining[~np.isin(remaining, batch)]

        known = {line: answer for line, answer in answers.items() if answer in (0, 1)}
        if len(set(known.values())) == 2:
            model = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
            ).fit(profiles.loc[list(known)], list(known.values()))

    if model is None:
        raise ValueError("The sampled records need at least one yes and one no to rank customers.")
    chances = model.predict_proba(profiles.loc[remaining])[:, 1]
    ranked = profiles.loc[remaining].assign(chance=chances)
    return ranked.sort_values("chance", ascending=False, kind="stable"), len(answers)


def print_shortlist(heading, ranked):
    print(f"\n{heading}")
    print(f"Start with these {min(CONTACT_BUDGET, len(ranked))} of {len(ranked):,} candidates.")
    shortlist = ranked.head(CONTACT_BUDGET)[["chance"]].rename(
        columns={"chance": "Estimated response"}
    )
    print(shortlist.rename_axis("CSV line").to_string(
        formatters={"Estimated response": "{:.0%}".format}
    ))


def main():
    customers = load_customers()
    ranked, lookups = rank_customers(customers)
    print(f"I looked up {lookups} past responses out of {len(customers):,} customer records "
          f"({lookups / len(customers):.1%}).")
    print("I started with a random sample, then checked customers whose responses "
          "were hardest for the model to call. Both lists use the same lookups.")
    print("Use the CSV line numbers to find the records. Estimates assume a campaign "
          "similar to the recorded one. Actual response to the new offer is unknown.")

    print_shortlist("Who should we contact first?", ranked)
    families = ranked.loc[ranked["KIDHOME"].gt(0) | ranked["TEENHOME"].gt(0)]
    print_shortlist("Who should we contact for the family campaign?", families)
    print("The family list includes households with at least one recorded child or teen.")


if __name__ == "__main__":
    main()
