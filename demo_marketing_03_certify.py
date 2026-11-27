"""Compare shopping and campaign response across customer groups."""

from math import sqrt
from statistics import NormalDist, mean, quantiles, variance

from demo_marketing_01_remember import CHANNELS, RESPONSE, customers, purchases


def split(rows, column, in_group):
    groups = ([], [])
    for row in rows:
        value = row[column]
        if value is not None:
            groups[0 if in_group(value) else 1].append(row)
    return groups


def compare(groups, measure, scale=1, comparisons=1):
    """Return group means and a large-sample interval for their difference."""
    first, second = (
        [value * scale for row in group if (value := measure(row)) is not None]
        for group in groups
    )
    if min(len(first), len(second)) < 2:
        return None
    a, b = mean(first), mean(second)
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * comparisons))
    margin = critical * sqrt(variance(first) / len(first) + variance(second) / len(second))
    return a, b, a - b - margin, a - b + margin, len(first), len(second)


def main():
    rows = [row for _, row in customers()]
    teens = split(rows, "TEENHOME", lambda count: count > 0)
    measures = [("Total", purchases)] + [
        (label, lambda row, column=column: row[column])
        for label, column in zip(("In store", "Online", "By catalog"), CHANNELS)
    ]

    print("Do families with teenagers shop differently?")
    print("Average purchases for households with teens versus households without teens:")
    differences = []
    for label, measure in measures:
        result = compare(teens, measure, comparisons=len(measures))
        if result is None:
            print(f"  {label}: too few known purchase counts to compare.")
            continue
        a, b, low, high, n_a, n_b = result
        if low > 0 or high < 0:
            scope = "overall" if label == "Total" else label.lower()
            differences.append(f"{'more' if a > b else 'fewer'} purchases {scope}")
        print(f"  {label}: {a:.1f} vs {b:.1f} ({n_a:,} vs {n_b:,} customers)."
              f" Estimated gap {low:+.2f} to {high:+.2f} purchases.")
    if differences:
        print("Yes. Households with teens made " + ", and ".join(differences) + ".")
    else:
        print("The data gives no clear evidence of a shopping difference.")
    print("The four ranges use a 95% confidence level across the comparisons.")

    print("\nDo big wine buyers respond more often?")
    spending = [row["MNTWINES"] for row in rows if row["MNTWINES"] is not None]
    if len(spending) < 2:
        print("Too few known wine spending amounts to identify big wine buyers.")
        return
    cutoff = quantiles(spending, n=4, method="inclusive")[2]
    wine = split(rows, "MNTWINES", lambda amount: amount >= cutoff)
    print(f"Big wine buyers spent at least {cutoff:g} on wine, the 75th-percentile cutoff.")
    result = compare(wine, lambda row: row[RESPONSE], scale=100)
    if result is None:
        print("Too few known campaign responses to compare.")
        return
    a, b, low, high, n_a, n_b = result
    print(f"  Recorded campaign response: {a:.1f}% of {n_a:,} big wine buyers"
          f" vs {b:.1f}% of {n_b:,} other buyers with known wine spend.")
    print(f"  Estimated gap: {a - b:+.1f} percentage points"
          f" (95% confidence interval {low:+.1f} to {high:+.1f}).")
    if low > 0:
        print("Yes. Big wine buyers responded more often in the recorded campaign.")
    elif high < 0:
        print("No. Big wine buyers responded less often in the recorded campaign.")
    else:
        print("The data gives no clear evidence of a response-rate difference.")
    print("\nEach comparison uses customers with known values for that measure.")
    print("These are historical comparisons. Future outreach may produce different results.")


if __name__ == "__main__":
    main()
