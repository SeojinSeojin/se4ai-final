"""Estimate campaign response and shopping frequency from customer records."""

from heapq import nsmallest
from itertools import chain
from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = {
    "AGE", "INCOME", "KIDHOME", "TEENHOME",
}
CHANNELS = {
    "in store": "NUMSTOREPURCHASES+",
    "online": "NUMWEBPURCHASES+",
    "by catalog": "NUMCATALOGPURCHASES+",
}
NEIGHBORS = 25


def profile_table(header, rows, fields):
    """Tell ezr which columns are available when making this prediction."""
    names = [name.rstrip("+-") if fields(name) else name + "X" for name in header]
    return ezr.Tbl(chain([names], rows))


def estimate(table, customer, target):
    """Average the recorded outcomes of the closest comparable customers."""
    comparable = (
        row for row in table.rows
        if row[target] != "?"
        and any(row[col.at] != "?" for col in table.x if customer[col.at] != "?")
    )
    neighbors = nsmallest(
        NEIGHBORS, comparable, key=lambda row: ezr.xdist(table, customer, row)
    )
    return mean(row[target] for row in neighbors) if neighbors else None


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    rows = list(source)
    Random(42).shuffle(rows)
    unseen, history = rows[:10], rows[10:]

    # Historical behavior is useful for callers, assuming it predates RESPONSE.
    def signup(name):
        return name in SIGNUP_FIELDS or name.startswith(("MARITAL_", "EDUCATION_"))

    campaign_table = profile_table(
        header, history,
        lambda name: name not in {"RESPONSE+", "Z_COSTCONTACT", "Z_REVENUE"},
    )
    signup_table = profile_table(header, history, signup)

    age, income, kids, teens = (
        header.index(name) for name in ("AGE", "INCOME", "KIDHOME", "TEENHOME")
    )
    print("Campaign calls")
    response = header.index("RESPONSE+")
    examples = [
        (estimate(campaign_table, customer, response), i, customer)
        for i, customer in enumerate(unseen, start=1)
    ]
    for chance, i, customer in examples:
        if chance is None:
            print(f"  Customer {i}: insufficient information to make a guess.")
            continue
        guess = "yes" if chance > 0.5 else "no"
        print(
            f"  Customer {i} (age {customer[age]}): guess {guess}. "
            f"{chance:.0%} of similar customers said yes."
        )
    print("  If call slots are limited, start with the highest yes estimates.")
    print("  These guesses assume the recorded shopping and campaign history was available before the call.")

    print("\nShopping forecast for a new sign-up")
    customer = unseen[0]
    print(
        f"  Example profile: age {customer[age]}, income {customer[income]}, "
        f"children at home {customer[kids]}, teens at home {customer[teens]}."
    )
    for channel, name in CHANNELS.items():
        count = estimate(signup_table, customer, header.index(name))
        if count is None:
            print(f"  {channel.capitalize()}: insufficient information to estimate purchases.")
        else:
            print(f"  {channel.capitalize()}: about {count:.1f} purchases on average.")
    print("  These estimates use the dataset's purchase counts, which have no stated time period.")


if __name__ == "__main__":
    main()
