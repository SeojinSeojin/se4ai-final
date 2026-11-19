"""Compare three ways to spend the same campaign contact budget."""

from pathlib import Path
from random import Random
from statistics import mean

import ezr
from demo_marketing_02_guess import HISTORY, NEIGHBORS, SIGNUP, predictions
from demo_marketing_04_flow import TARGET


PAST_CAMPAIGNS = "ACCEPTEDCMPOVERALL"
PURCHASES = HISTORY[3:]


def verdict(label, advice, baseline):
    difference = advice - baseline
    if difference == 0:
        print(f"{label} We found the same number of responders.")
    else:
        direction = "more" if difference > 0 else "fewer"
        answer = "Yes" if difference > 0 else "No"
        print(f"{label} {answer}. We found {abs(difference)} {direction} responders.")


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    names = next(source)
    income, spend, tenure, past, response = map(
        names.index, ("INCOME", "MNTTOTAL", "CUSTOMER_DAYS+", PAST_CAMPAIGNS, TARGET)
    )
    channels = [names.index(name) for name in PURCHASES]
    required = [income, spend, tenure, past, response, *channels]
    records = [(number, row) for number, row in enumerate(source, 1)
               if all(row[i] != "?" for i in required)]
    Random(42).shuffle(records)
    split = len(records) // 5
    test, train = records[:split], records[split:]
    budget = max(1, len(test) // 5)

    features = SIGNUP + HISTORY + (PAST_CAMPAIGNS,)
    scores = {number: score for number, _, score in
              predictions(names, train, test, features, TARGET)}
    # Give both inputs to the current rule equal weight on ezr's common scale.
    spending = ezr.adds(row[spend] for _, row in train)
    acceptances = ezr.adds(row[past] for _, row in train)
    methods = (
        ("Similar customers", lambda number, row: scores[number]),
        ("Highest income", lambda number, row: row[income]),
        ("Past spending + yeses", lambda number, row:
         ezr.norm(spending, row[spend]) + ezr.norm(acceptances, row[past])),
    )

    print(f"We gave each rule {budget} contacts among the same {len(test):,} "
          f"customers, selected at random and kept separate from the "
          f"{len(train):,} records used to build the rankings.")
    print(f"Our advice ranks customers by how often their {NEIGHBORS} closest "
          "matches said yes, using household details, shopping history and past campaign yeses.")
    print("Sam's current rule gives equal weight to past spending and past campaign yeses "
          "after putting them on the same scale. Ties use data record order.")
    print("\nContact rule | Said yes | Yes rate | Past spend avg. | "
          "Past purchases avg. | Customer days avg.")
    counts, past_spending = [], []
    for label, score in methods:
        selected = sorted(test, key=lambda item: (-score(*item), item[0]))[:budget]
        rows = [row for _, row in selected]
        yes = sum(row[response] == 1 for row in rows)
        counts.append(yes)
        past_spending.append(mean(row[spend] for row in rows))
        print(f"{label} | {yes}/{budget} | {yes / budget:.1%} | "
              f"{past_spending[-1]:,.0f} | "
              f"{mean(sum(row[i] for i in channels) for row in rows):.1f} | "
              f"{mean(row[tenure] for row in rows):,.0f}")

    print()
    advice, richest, current = counts
    verdict("Better than calling the richest customers for campaign response?", advice, richest)
    if past_spending[0] < past_spending[1]:
        print("The highest-income group had higher average past spending.")
    verdict("More responders than Sam's current rule?", advice, current)
    print("The yes counts come from the last recorded campaign. The spending, purchase "
          "and customer-day figures describe past behavior. A randomized campaign "
          "would measure whether contacting these customers increases sales or retention.")


if __name__ == "__main__":
    main()
