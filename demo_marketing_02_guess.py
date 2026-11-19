"""Estimate campaign response and purchases from similar past customers."""

from heapq import nsmallest
from itertools import chain
from random import Random
from statistics import mean

import ezr
from demo_marketing_01_remember import FEATURES, PURCHASE_CHANNELS


SIGNUP_FEATURES = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CAMPAIGN_FEATURES = (*SIGNUP_FEATURES, *FEATURES, *(f"ACCEPTEDCMP{i}" for i in range(1, 6)))
RESPONSE = "RESPONSE+"
NEIGHBORS = 25


def fit(names, rows, features, targets):
    header = [*features, *targets]
    columns = [names.index(name) for name in header]
    return ezr.Tbl(chain([header], ([row[i] for i in columns] for row in rows)))


def guess(model, profile):
    nearby = nsmallest(NEIGHBORS, model.rows, key=lambda row: ezr.xdist(model, profile, row))
    return [
        mean(row[col.at] for row in nearby if row[col.at] != "?")
        if any(row[col.at] != "?" for row in nearby) else None
        for col in model.y
    ]


def main():
    source = ezr.csv("data/Marketing_Analytics.csv")
    names = next(source)
    records = list(enumerate(source, start=1))
    Random(42).shuffle(records)
    test_size = len(records) // 10
    example_number = records[0][0]
    rows = [row for _, row in records]
    training, test = rows[test_size:], rows[:test_size]

    campaign = fit(names, training, CAMPAIGN_FEATURES, (RESPONSE,))
    shopping = fit(names, training, SIGNUP_FEATURES, PURCHASE_CHANNELS)
    campaign_test = fit(names, test, CAMPAIGN_FEATURES, (RESPONSE,))
    shopping_test = fit(names, test, SIGNUP_FEATURES, PURCHASE_CHANNELS)

    replies = [guess(campaign, row)[0] for row in campaign_test.rows]
    purchases = [guess(shopping, row) for row in shopping_test.rows]

    print("Should we expect a yes if we call?")
    chance = replies[0]
    if chance is None:
        print(f"Example customer (CSV record {example_number}) has too little response history among similar customers.")
    else:
        answer = "Yes" if chance >= 0.5 else "No"
        print(f"Example customer (CSV record {example_number}) — {answer}. "
              f"{chance:.0%} of similar customers said yes in the recorded campaign.")
    print("The estimate uses shopping history and earlier campaign replies. "
          "Use higher scores to prioritize calls when the budget is tight.")
    scored = sorted(
        ((score, row[-1]) for score, row in zip(replies, campaign_test.rows)
         if score is not None and row[-1] in (0, 1)),
        key=lambda pair: pair[0], reverse=True,
    )
    if scored:
        top = scored[:max(1, len(scored) // 10)]
        print(f"In the historical check, {mean(reply for _, reply in top):.0%} "
              f"of the {len(top)} highest-scored customers said yes, "
              f"compared with {mean(reply for _, reply in scored):.0%} overall.")

    print("\nHow often will a new sign-up shop?")
    print(f"Example sign-up (CSV record {example_number}), using only age, income "
          "and counts of children and teens at home.")
    labels = {"NUMSTOREPURCHASES+": "In store", "NUMWEBPURCHASES+": "Online",
              "NUMCATALOGPURCHASES+": "By catalog"}
    for channel, label in labels.items():
        i = PURCHASE_CHANNELS.index(channel)
        at = shopping_test.y[i].at
        estimate = purchases[0][i]
        errors = [abs(pred[i] - row[at]) for pred, row in zip(purchases, shopping_test.rows)
                  if pred[i] is not None and row[at] != "?"]
        count = "unavailable" if estimate is None else f"{estimate:.1f} purchases"
        error = f" (average error {mean(errors):.1f} purchases)" if errors else ""
        print(f"  {label} — {count}{error}")
    print("These are counts over the purchase-history window recorded in the data.")
    print(f"Historical check used {test_size:,} customers held out from training. "
          "CSV record 1 is the first customer after the header.")


if __name__ == "__main__":
    main()
