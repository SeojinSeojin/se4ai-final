"""Compare recorded shopping and campaign response for Sam's customer groups."""

from math import sqrt
from statistics import NormalDist, quantiles

import ezr
from demo_marketing_01_remember import purchases
from demo_marketing_02_guess import CHANNELS, DATA


def compare(rows, group, outcome, confidence=0.95):
    first, second = ezr.Num(), ezr.Num()
    for row in rows:
        member, value = group(row), outcome(row)
        if member != "?" and value != "?":
            ezr.add(first if member else second, value)

    if min(first.n, second.n) < 2:
        return None
    a, b = ezr.mid(first), ezr.mid(second)
    se = sqrt(ezr.div(first)**2 / first.n + ezr.div(second)**2 / second.n)
    margin = NormalDist().inv_cdf((1 + confidence) / 2) * se
    return a, b, a - b - margin, a - b + margin, first.n, second.n


def main():
    source = ezr.csv(DATA)
    header = next(source)
    rows = [dict(zip(header, row)) for row in source]

    def has_teen(row):
        teens = row["TEENHOME"]
        return "?" if teens == "?" else teens > 0

    measures = [
        ("Total purchases", lambda row: purchases(*(row[col] for _, col in CHANNELS))),
        *((label, lambda row, col=col: row[col]) for label, col in CHANNELS),
    ]
    print("1. Do households with teenagers shop differently?")
    print("Average recorded purchases per customer with teens versus without teens.")
    differences = []
    for label, outcome in measures:
        result = compare(rows, has_teen, outcome, 1 - 0.05 / len(measures))
        if result is None:
            print(f"  {label} — too few records to compare.")
            continue
        a, b, low, high, n_a, n_b = result
        print(f"  {label} — {a:.2f} vs {b:.2f} ({n_a:,} vs {n_b:,} customers). "
              f"Estimated gap {a-b:+.2f}, adjusted range {low:+.2f} to {high:+.2f}.")
        if low > 0 or high < 0:
            differences.append(f'{"more" if low > 0 else "fewer"} {label.lower()}'
                               if label == "Total purchases"
                               else f'{"more" if low > 0 else "fewer"} purchases {label.lower()}')
    if differences:
        print("Yes, in these records households with teens made " + ", ".join(differences) + ".")
    else:
        print("The records do not show a clear difference in these purchase counts.")

    print("\n2. Do big wine buyers respond more often?")
    wine = [row["MNTWINES"] for row in rows if row["MNTWINES"] != "?"]
    if len(wine) < 2:
        print("Too few wine spending records to compare.")
        return
    cutoff = quantiles(wine, n=4, method="inclusive")[-1]

    def big_wine_buyer(row):
        spend = row["MNTWINES"]
        return "?" if spend == "?" else spend >= cutoff

    print(f"Big wine buyers spent at least {cutoff:g} on wine, the top-quarter cutoff.")
    result = compare(rows, big_wine_buyer, lambda row: row["RESPONSE+"])
    if result is None:
        print("Too few recorded responses to compare.")
        return
    a, b, low, high, n_a, n_b = result
    verdict = ("Yes, they responded more often." if low > 0 else
               "No, they responded less often." if high < 0 else
               "The records do not show a clear difference.")
    print(f"{verdict} {a:.1%} of big wine buyers ({n_a:,} customers) responded "
          f"to the last campaign versus {b:.1%} of other buyers ({n_b:,} customers).")
    print(f"The gap was {(a-b)*100:+.1f} percentage points "
          f"(approximate 95% range {low*100:+.1f} to {high*100:+.1f}).")
    print("\nThe comparisons skip missing values and describe past behavior. "
          "They do not establish cause or predict the lift from a new campaign.")


if __name__ == "__main__":
    main()
