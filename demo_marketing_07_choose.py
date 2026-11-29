"""Rank customers for two campaigns using a limited response lookup budget."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from demo_marketing_02_guess import CAMPAIGN, RESPONSE
from demo_marketing_04_flow import fit_coupon_model


CHECK_SIZE = 200
SEED_SIZE = 48
BATCH_SIZE = 16
TRAIN_LIMIT = 240
CONTACT_SLOTS = 10


def family_mask(customers):
    return customers["KIDHOME"].gt(0) | customers["TEENHOME"].gt(0)


def response_scores(model, customers):
    return pd.Series(model.predict_proba(customers[CAMPAIGN])[:, 1], index=customers.index)


def learn(pool, check, responses):
    seen = pool.sample(n=SEED_SIZE, random_state=42).index
    outcomes = responses.loc[seen]
    check_outcomes = responses.loc[check.index]
    families = family_mask(check)
    groups = [check.index, check.index[families]]
    targets = [check_outcomes.loc[group] for group in groups]
    baselines = [target.mean() for target in targets]

    while True:
        if outcomes.nunique() == 2:
            model = fit_coupon_model(pool.loc[seen].assign(**{RESPONSE: outcomes}), CAMPAIGN)
            scores = response_scores(model, check)
            precision = [
                average_precision_score(target, scores.loc[target.index])
                for target in targets
            ]
            reached = all(score >= 2 * baseline for score, baseline in zip(precision, baselines))
            if reached or len(seen) >= TRAIN_LIMIT:
                return model, len(seen), reached, zip(precision, baselines)
            remaining = pool.drop(index=seen)
            # Ask about records where the model is least certain.
            next_rows = response_scores(model, remaining).sub(0.5).abs().nsmallest(BATCH_SIZE).index
        else:
            next_rows = pool.drop(index=seen).sample(n=BATCH_SIZE, random_state=42).index
        seen = seen.append(next_rows)
        outcomes = pd.concat([outcomes, responses.loc[next_rows]])


def print_shortlist(heading, scores):
    print(f"\n{heading}")
    for rank, (row, score) in enumerate(scores.nlargest(CONTACT_SLOTS).items(), start=1):
        print(f"  {rank:2}. CSV line {row + 2:4}   Estimated response chance {score:.1%}")


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")
    responses = customers.pop(RESPONSE).dropna()
    history, candidates = train_test_split(
        customers.loc[responses.index], test_size=0.25, random_state=42
    )
    pool, check = train_test_split(history, test_size=CHECK_SIZE, random_state=42)
    candidates = pd.concat([candidates, customers.loc[~customers.index.isin(responses.index)]])
    model, looked_up, reached, metrics = learn(pool, check, responses)

    print(f"We looked up {looked_up} past responses to train and {len(check)} to check "
          f"the rankings ({looked_up + len(check)} total out of {len(responses):,} available).")
    print("We started with a random sample. If either ranking fell short of twice its "
          "random-ranking benchmark, we checked more responses where the model was "
          "least sure, up to the training lookup limit.")
    print("Both rankings reached the target on the check sample." if reached else
          "We reached the training lookup limit before both rankings met the target.")
    for label, (score, baseline) in zip(["All customers", "Families"], metrics):
        print(f"  {label} ranking score (average precision) {score:.1%}, "
              f"versus a {baseline:.1%} yes rate as the random-ranking benchmark.")

    scores = response_scores(model, candidates)
    families = candidates.index[family_mask(candidates)]
    print(f"\nThe two lists each show up to {CONTACT_SLOTS} contacts, an example budget. "
          f"We ranked {len(candidates):,} candidates without looking up their responses. "
          "Use the CSV line numbers to find the records.")
    print_shortlist("1. Who should we contact first?", scores)
    print_shortlist("2. Who should we contact for the family campaign?", scores.loc[families])
    print("\nThe family list includes households with a child or teen at home. "
          "Its estimates use past offers as a guide for the new campaign.")


if __name__ == "__main__":
    main()
