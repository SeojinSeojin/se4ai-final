"""Check two customer segments against recorded shopping and campaign outcomes."""

from math import sqrt
from statistics import mean, quantiles

import ezr
from demo_marketing_01_remember import PURCHASE_CHANNELS
from demo_marketing_02_guess import RESPONSE


def split(rows, column, cutoff):
    above, rest = [], []
    for row in rows:
        value = row[column]
        if value != "?":
            (above if value > cutoff else rest).append(row)
    return above, rest


def values(rows, column):
    return [row[column] for row in rows if row[column] != "?"]


def main():
    source = ezr.csv("data/Marketing_Analytics.csv")
    names = next(source)
    rows = list(source)

    teens, no_teens = split(rows, names.index("TEENHOME"), 0)
    print("Do households with teens shop differently?")
    print("Yes. In this history, households with teens spent less overall and made more deal purchases.")
    print(f"  Averages for {len(teens):,} households with teens vs. {len(no_teens):,} without:")
    metrics = zip(
        ("MNTTOTAL", *PURCHASE_CHANNELS, "NUMDEALSPURCHASES+"),
        ("Total spend", "Online purchases", "Catalog purchases", "In-store purchases", "Deal purchases"),
    )
    for name, label in metrics:
        column = names.index(name)
        a, b = values(teens, column), values(no_teens, column)
        result = "difference detected" if not ezr.same(a, b) else "no clear difference"
        print(f"  {label}: {mean(a):,.1f} vs. {mean(b):,.1f} ({result})")

    wine = names.index("MNTWINES")
    cutoff = quantiles(values(rows, wine), n=4)[2]
    high, rest = split(rows, wine, cutoff)
    response = names.index(RESPONSE)
    a, b = values(high, response), values(rest, response)
    high_rate, rest_rate = mean(a), mean(b)
    gap = high_rate - rest_rate
    margin = 1.96 * sqrt(high_rate * (1 - high_rate) / len(a) + rest_rate * (1 - rest_rate) / len(b))
    print("\nDo big wine buyers respond more often?")
    print(f"Yes. In the recorded campaign, {high_rate:.1%} of the {len(a):,} big wine buyers "
          f"responded, compared with {rest_rate:.1%} of the {len(b):,} other buyers.")
    print(f"  Big wine buyers spent over {cutoff:,.0f} on wine, putting them in roughly the top quarter.")
    print(f"  The gap was {100 * gap:.1f} percentage points "
          f"(approximate 95% confidence interval: {100 * (gap - margin):.1f} to "
          f"{100 * (gap + margin):.1f} points).")
    print("\nThese comparisons describe past behavior. They do not establish what caused the differences "
          "or how customers will respond to a new offer.")


if __name__ == "__main__":
    main()
