"""Estimate campaign response and channel purchases from similar customers."""

from heapq import nsmallest
from pathlib import Path
from random import Random
from statistics import mean

import ezr


SIGNUP = {"INCOME", "KIDHOME", "TEENHOME", "AGE"}
CHANNELS = (
    ("In store", "NUMSTOREPURCHASES+"),
    ("Online", "NUMWEBPURCHASES+"),
    ("By catalog", "NUMCATALOGPURCHASES+"),
)
RESPONSE = "RESPONSE+"


def training_table(headers, rows, targets, signup_only=False):
    names = []
    for name in headers:
        allowed = name in SIGNUP or name.startswith(("MARITAL_", "EDUCATION_"))
        if name in targets:
            names.append(name)
        elif name.endswith(("X", "+", "-", "!")) or (signup_only and not allowed):
            names.append(name + "X")
        else:
            names.append(name)
    return ezr.Tbl([names, *rows])


def predict(table, customer, target):
    candidates = (row for row in table.rows if row[target] != "?")
    neighbors = nsmallest(30, candidates, key=lambda row: ezr.xdist(table, customer, row))
    return mean(row[target] for row in neighbors)


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    headers, *rows = ezr.csv(str(path))
    Random(42).shuffle(rows)
    split = len(rows) // 5
    holdout, history = rows[:split], rows[split:]
    response = headers.index(RESPONSE)
    campaign = training_table(headers, history, {RESPONSE})

    scored = [
        (predict(campaign, row, response), row[response])
        for row in holdout
        if row[response] != "?"
    ]
    highest = sorted(scored, key=lambda pair: pair[0], reverse=True)[:len(scored) // 5]
    chance, _ = scored[0]

    print("Who should we call about the next campaign?")
    guess = "yes" if chance >= 0.5 else "no"
    print(f"  My guess for one example customer is {guess}. "
          f"{chance:.0%} of similar customers said yes.")
    print("  Start with the customers who have the highest estimated chance of saying yes.")
    print(f"  In a check on {len(scored)} customers set aside for testing, "
          f"{mean(actual for _, actual in highest):.0%} of the highest-scoring fifth "
          f"said yes, versus {mean(actual for _, actual in scored):.0%} overall.")
    print("  The estimate assumes the shopping history and earlier campaign replies are known before the call.")
    print()

    channel_names = {name for _, name in CHANNELS}
    shopping = training_table(headers, history, channel_names, signup_only=True)
    example = holdout[0]
    print("How often might a new customer shop with us?")
    print("  For one example sign-up, using only household and demographic details:")
    for label, name in CHANNELS:
        target = headers.index(name)
        count = predict(shopping, example, target)
        print(f"  {label}: about {count:.1f} purchases over the period covered by the records.")
    print("  The CSV gives no time window for these counts, so they are not monthly rates.")


if __name__ == "__main__":
    main()
