"""Compare three ways to fill the same campaign contact list."""

from bisect import bisect_right
from pathlib import Path
from random import Random
from statistics import mean

import ezr
from demo_marketing_01_remember import CHANNELS
from demo_marketing_02_guess import CAMPAIGN_FIELDS


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    names = next(source)
    fields = (*CAMPAIGN_FIELDS, "ACCEPTEDCMPOVERALL", "RESPONSE+")
    positions = [names.index(name) for name in fields]
    rows = [[record[at] for at in positions] for record in source]
    rows = [row for row in rows if "?" not in row and row[-1] in (0, 1)]

    # Keep matching customer profiles together so they cannot cross the split.
    profiles = list(dict.fromkeys(tuple(row[:-1]) for row in rows))
    Random(1).shuffle(profiles)
    test_profiles = set(profiles[:len(profiles) // 3])
    history, test = [], []
    for row in rows:
        (test if tuple(row[:-1]) in test_profiles else history).append(row)

    table = ezr.Tbl([[name.rstrip("+-") for name in fields[:-1]] + ["RESPONSE+"], *history])
    ezr.the.Leaf = 50
    tree = ezr.tree(table, table.rows)
    income, spend, past, recency, tenure = (
        fields.index(name) for name in
        ("INCOME", "MNTTOTAL", "ACCEPTEDCMPOVERALL", "RECENCY", "CUSTOMER_DAYS+")
    )
    channels = [fields.index(name) for name in CHANNELS]
    spending, acceptances = (sorted(row[at] for row in test) for at in (spend, past))

    def current_rule(row):
        return bisect_right(spending, row[spend]) + bisect_right(acceptances, row[past])

    budget = len(test) // 10
    print(f"We used {len(history):,} customer records to learn which profiles respond, "
          f"then compared three ways to choose {budget} contacts from {len(test):,} "
          "held-out records (about one in ten).")
    print("The advice ranks customers by the last-campaign acceptance rate of similar "
          "customers in the training records. The current rule gives equal weight "
          "to a customer's spending rank and past campaign acceptance rank. "
          "For all three lists, customers who bought more recently come first when scores tie.")
    print("\nWhat each list would have found in the last recorded campaign")
    results = []
    for label, score in (
        ("Response-based advice", lambda row: 1 - ezr.leaf(tree, row).mu),
        ("Highest-income customers", lambda row: row[income]),
        ("High spend and past acceptances", current_rule),
    ):
        selected = sorted(test, key=lambda row: (-score(row), row[recency]))[:budget]
        yes = sum(row[-1] for row in selected)
        results.append(yes)
        purchases = mean(sum(row[at] for at in channels) for row in selected)
        days = mean(row[tenure] for row in selected)
        print(f"  {label}: {yes} of {budget} accepted ({yes / budget:.1%}), "
              f"with {purchases:.1f} past purchases and {days:,.0f} days as a customer on average.")

    for question, baseline in zip((
        "Does the advice beat contacting the richest customers on response?",
        "Does it find more responders than the current rule?",
    ), results[1:]):
        gap = results[0] - baseline
        if gap == 0:
            answer = "Both lists found the same number of responders."
        else:
            direction = "more" if gap > 0 else "fewer"
            answer = f"{'Yes' if gap > 0 else 'No'}, it found {abs(gap)} {direction} responders."
        print(f"\n{question} {answer}")

    print("\nThese are historical results. Purchases and time as a customer describe the "
          "people selected. Future sales, retention and the added effect of outreach "
          "would need to be measured in a live campaign.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
