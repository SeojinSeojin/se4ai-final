"""Compare shopping and campaign outcomes across customer groups."""

from math import sqrt
from statistics import NormalDist, mean, quantiles, variance

from demo_marketing_01_remember import RESPONSE, read_customers
from demo_marketing_02_guess import CHANNELS


SHOPPING = {
    "purchases": "Total purchases",
    **{key: f"{label} purchases" for key, label in CHANNELS.items()},
    "NUMDEALSPURCHASES+": "Purchases using a deal",
    "MNTWINES": "Wine spending",
}


def compare(groups, field, critical):
    values = [[row[field] for row in group if row[field] is not None]
              for group in groups]
    if any(len(sample) < 2 for sample in values):
        return None
    first, second = map(mean, values)
    margin = critical * sqrt(sum(variance(sample) / len(sample) for sample in values))
    gap = first - second
    return first, second, gap - margin, gap + margin, tuple(map(len, values))


def split(rows, field, cutoff):
    known = [row for row in rows if row[field] is not None]
    return ([row for row in known if row[field] >= cutoff],
            [row for row in known if row[field] < cutoff])


def print_shopping(rows):
    print("Do households with teenagers shop differently?")
    groups = split(rows, "TEENHOME", 1)
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(SHOPPING)))
    changes = []
    for field, label in SHOPPING.items():
        result = compare(groups, field, critical)
        if result is None:
            print(f"  {label} | Too few records to compare.")
            continue
        first, second, low, high, counts = result
        direction = "higher" if low > 0 else "lower" if high < 0 else "unclear"
        if direction != "unclear":
            changes.append(f"{direction} {label.lower()}")
        print(f"  {label} | {first:.1f} with teens vs {second:.1f} without "
              f"(averages for {counts[0]:,} vs {counts[1]:,} customers) "
              f"| Gap {first - second:+.1f}, likely range {low:+.1f} to {high:+.1f}")
    if changes:
        print(f"Yes. The clearest differences are {', '.join(changes)}.")
    else:
        print("The comparisons show no clear shopping differences.")
    print("The ranges allow for checking several shopping measures at once.")


def print_campaign(rows):
    print("\nDid big wine buyers respond more often to the last campaign?")
    spending = [row["MNTWINES"] for row in rows if row["MNTWINES"] is not None]
    if len(spending) < 2:
        print("Too few customers have a wine spending record to compare.")
        return
    cutoff = quantiles(spending, n=4, method="inclusive")[-1]
    print(f"Big wine buyers are the top quarter by recorded wine spending "
          f"({cutoff:g} or more, including ties).")
    result = compare(split(rows, "MNTWINES", cutoff), RESPONSE, NormalDist().inv_cdf(0.975))
    if result is None:
        print("Too few known campaign results to compare.")
        return
    first, second, low, high, counts = result
    answer = ("Yes." if low > 0 else "No, they responded less often." if high < 0
              else "The data does not show a clear difference.")
    print(f"{answer} {first:.1%} of big wine buyers responded "
          f"({counts[0]:,} with known results), compared with {second:.1%} "
          f"of other customers ({counts[1]:,} with known results).")
    print(f"The gap was {(first - second) * 100:+.1f} percentage points "
          f"(likely range {low * 100:+.1f} to {high * 100:+.1f}).")


def main():
    rows = [row for _, row in read_customers()]
    print_shopping(rows)
    print_campaign(rows)
    print("\nRanges are approximate 95% confidence intervals. Each comparison uses "
          "customers with both records available.")
    print("These patterns describe past customers. A small outreach test can "
          "check whether they carry over to the next campaign.")


if __name__ == "__main__":
    main()
