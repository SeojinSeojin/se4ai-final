"""Prioritize campaign outreach from a small sample of past responses."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from demo_marketing_01_remember import CHANNELS, load_customers
from demo_marketing_04_flow import COUPON_SHARE, coupon_advice, fit_coupon_policy


RESPONSE_BUDGET = 120
SEED_SIZE = 40
BATCH_SIZE = 20
SHORTLIST_SIZE = 10


def learn_with_few_responses(profiles, look_up, fields):
    """Start with a random sample, then look up a mix of uncertain and random cases."""
    rng = np.random.default_rng(42)
    remaining = profiles.sample(frac=1, random_state=rng)
    batch = remaining.iloc[:SEED_SIZE]
    labeled = []
    for start in range(0, RESPONSE_BUDGET - SEED_SIZE + 1, BATCH_SIZE):
        labeled.append(batch.assign(RESPONSE=look_up(batch.index)))
        remaining = remaining.drop(index=batch.index)
        examples = pd.concat(labeled).dropna(subset=["RESPONSE"])
        if examples["RESPONSE"].nunique() == 2:
            policy = fit_coupon_policy(examples, fields)
        else:
            policy = None

        if start + SEED_SIZE == RESPONSE_BUDGET:
            break
        if policy is None:
            batch = remaining.iloc[:BATCH_SIZE]
            continue
        _, chances = coupon_advice(policy, remaining[fields])
        uncertain = pd.Series(abs(chances - 0.5), index=remaining.index)
        uncertain = uncertain.nsmallest(BATCH_SIZE // 2).index
        random = remaining.drop(index=uncertain).sample(BATCH_SIZE // 2, random_state=rng)
        batch = remaining.loc[uncertain.union(random.index)]

    if policy is None:
        raise ValueError("The response sample needs at least one yes and one no.")
    return policy


def report(scores, checked_scores, responses):
    priority = scores.nlargest(SHORTLIST_SIZE)
    top_tenth = checked_scores.nlargest(max(1, int(len(checked_scores) * COUPON_SHARE)))
    actual = responses.loc[checked_scores.index]
    hits = actual.loc[top_tenth.index].dropna()
    print(f"  Start with CSV rows {', '.join(map(str, priority.index))}, in priority order.")
    print(f"  In the separate historical check, {int(hits.sum())} of {len(hits)} "
          f"customers in the top tenth responded ({hits.mean():.0%}), compared "
          f"with {actual.mean():.0%} across all {actual.count():,} checked customers.")


def main():
    customers = load_customers()
    outcomes = customers["RESPONSE"]
    profiles = customers.drop(columns="RESPONSE")
    fields = CHANNELS + [
        "AGE", "INCOME", "KIDHOME", "TEENHOME", "RECENCY", "CUSTOMER_DAYS",
        "MNTTOTAL", "MNTWINES", "ACCEPTEDCMPOVERALL",
    ]
    pool, check = train_test_split(profiles, test_size=0.25, random_state=42)
    consulted = []

    def look_up(rows):
        consulted.extend(rows)
        return outcomes.loc[rows]

    policy = learn_with_few_responses(pool, look_up, fields)
    candidates = profiles.drop(index=consulted)
    _, chances = coupon_advice(policy, candidates[fields])
    scores = pd.Series(chances, index=candidates.index)
    checked_scores = scores.loc[check.index]
    checked_outcomes = outcomes.loc[check.index]

    print("Who should get the first mailers or calls?")
    print(f"  The ranking used {len(consulted)} past response lookups out of "
          f"{len(pool):,} available for training.")
    print("  We started with a random sample, then used some lookups on customers")
    print("  whose response was hardest to call and kept sampling others at random.")
    print(f"  The historical check used {len(check):,} additional records after scoring.")
    print("  CSV row numbers count the header as row 1.")
    report(scores, checked_scores, checked_outcomes)

    print("\nWho should get the new family offer?")
    families = profiles["KIDHOME"].gt(0) | profiles["TEENHOME"].gt(0)
    print("  We used the same ranking and kept households with a recorded child or teenager.")
    report(scores.loc[families], checked_scores.loc[families], checked_outcomes)
    print("  The family ranking uses past campaign responses to guide the new offer.")


if __name__ == "__main__":
    main()
