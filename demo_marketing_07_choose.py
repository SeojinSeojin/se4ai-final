"""Choose paid outreach candidates after a small number of response lookups."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from demo_marketing_01_remember import CHANNELS, load_customers
from demo_marketing_04_flow import MAIL_SHARE, RESPONSE, coupon_advice, fit_coupon_rule

LOOKUP_BUDGET = 60
BATCH_SIZE = 10


def learn_from_lookups(pool, outcomes, features):
    remaining = pool.sample(frac=1, random_state=42)
    history = remaining.iloc[:0]
    looked_up = 0
    rule = None
    while looked_up < LOOKUP_BUDGET and not remaining.empty:
        batch_size = min(BATCH_SIZE, LOOKUP_BUDGET - looked_up)
        if rule is None:
            batch = remaining.head(batch_size)
        else:
            chances, _ = coupon_advice(rule, remaining[features])
            # Learn from cases where the current model is least sure.
            batch = remaining.iloc[np.argsort(abs(chances - 0.5), kind="stable")[:batch_size]]
        remaining = remaining.drop(batch.index)
        looked_up += len(batch)
        history = pd.concat([
            history, batch.assign(**{RESPONSE: outcomes.loc[batch.index]}).dropna(subset=[RESPONSE])
        ])
        if history[RESPONSE].nunique() == 2:
            rule = fit_coupon_rule(history, features)
    return rule, remaining, looked_up


def show_choices(title, candidates, review_outcomes):
    ranked = candidates.sort_values("chance", ascending=False, kind="stable")
    print(f"\n{title}")
    if ranked.empty:
        print("No eligible customers found.")
        return

    print("Start with these customers in order. Use the CSV line to find each record.")
    for row in ranked.head(10).itertuples():
        print(f"  Line {row.csv_line:>4}   {row.chance:>5.0%} estimated chance of responding")

    review = ranked.loc[ranked.index.intersection(review_outcomes.index)]
    top_review = review.head(max(1, int(len(review) * MAIL_SHARE)))
    all_responses = review_outcomes.reindex(review.index).dropna()
    top_responses = review_outcomes.reindex(top_review.index).dropna()
    if len(top_responses):
        print(f"In the separate check, {int(top_responses.sum())} of {len(top_responses)} "
              f"customers in the highest-scoring {MAIL_SHARE:.0%} responded last time "
              f"({top_responses.mean():.0%}), versus {all_responses.mean():.0%} overall.")


def main():
    customers = load_customers()
    outcomes = customers.pop(RESPONSE)
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    features = ["RECENCY", "purchases", "MNTTOTAL", "CUSTOMER_DAYS+", "KIDHOME", "TEENHOME"]
    pool, review = train_test_split(customers, test_size=0.25, random_state=42)
    rule, remaining, looked_up = learn_from_lookups(pool, outcomes, features)
    print(f"Training checked {looked_up:,} past responses out of {len(pool):,} available "
          "records in the training pool.")
    print("After a random start, it checked customers whose response was hardest to predict.")
    if rule is None:
        print("The responses checked did not include both a yes and a no, so no shortlist "
              "could be estimated.")
        return

    candidates = customers.loc[remaining.index.union(review.index)].copy()
    candidates["chance"], _ = coupon_advice(rule, candidates[features])
    review_outcomes = outcomes.loc[review.index]
    print(f"A separate {len(review):,}-customer sample was reserved to check the rankings.")
    print("The estimates use shopping activity, time as a customer, and children at home.")
    print("The CSV header is line 1.")

    show_choices("1. Who should get the first calls or mailings?", candidates, review_outcomes)
    family = candidates["KIDHOME"].gt(0) | candidates["TEENHOME"].gt(0)
    show_choices("2. Who should get the family campaign? Children and teens both count.",
                 candidates.loc[family], review_outcomes)
    print("\nThe rankings estimate response based on the last campaign. "
          "The new family offer may get different results.")


if __name__ == "__main__":
    main()
