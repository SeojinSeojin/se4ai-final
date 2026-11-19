"""Compare churn by monthly price and streaming subscription."""

from collections import defaultdict
from statistics import mean, median

import ezr
from demo_telco_03_remember import churn_rate
from demo_telco_04_remember_guess import BILL, DATA

SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")


def group_accounts(customers, services, bill_band=None):
    groups = defaultdict(list)
    for row in customers:
        key = tuple(row[name] for name in (*services, "contract"))
        key += (row["tenure"] // 12,)
        if bill_band:
            key += (row[BILL] // bill_band,)
        groups[key].append(row)
    return groups.values()


def compare(groups, split, first, second):
    """Weight each within-group comparison by the number of accounts it represents."""
    count = 0
    rates = [0, 0]
    bills = [0, 0]
    for group in groups:
        is_second = split(group)
        cohorts = ([], [])
        for row in group:
            cohorts[is_second(row)].append(row)
        if not all(cohorts):
            continue
        size = len(group)
        count += size
        for index, cohort in enumerate(cohorts):
            outcomes = ezr.adds((row["churn"] for row in cohort), ezr.Sym())
            rates[index] += size * churn_rate(outcomes)
            bills[index] += size * mean(row[BILL] for row in cohort)
    if not count:
        print("  No comparable accounts.")
        return
    first_rate, second_rate = (rate / count for rate in rates)
    print(f"  {first} had {first_rate:.2%} churn. {second} had {second_rate:.2%} churn "
          f"({100 * (second_rate - first_rate):+.1f} percentage points "
          f"across {count:,} comparable accounts).")
    print(f"  Average monthly bills in the same comparison: "
          f"${bills[0] / count:.2f} vs ${bills[1] / count:.2f}.")


def above_median(group):
    cutoff = median(row[BILL] for row in group)
    return lambda row: row[BILL] > cutoff


def has_streaming(row):
    return any(row[name] == "Yes" for name in STREAMING)


def main():
    source = ezr.csv(DATA)
    header = next(source)
    customers = []
    for values in source:
        row = dict(zip(header, values))
        if (row["churn"] in ("Yes", "No")
                and all(row[name] != "?" for name in
                        (*SERVICES, *STREAMING, "contract", "tenure", BILL))):
            customers.append(row)

    print("1. Do customers who pay more for the same services leave more often?")
    print("  Compare accounts with the same services (including streaming), contract "
          "and time as a customer in 12-month bands. In each group, split bills "
          "at the median. Only groups with both sides count, and larger groups "
          "carry more weight.")
    compare(group_accounts(customers, (*SERVICES, *STREAMING)), above_median,
            "At or below the median bill", "Above the median bill")
    print("  Churn was nearly the same for the small price differences observed here. "
          "The effect of a larger price change remains unknown.")

    print("\n2. Are streaming add-ons linked to better retention or more churn?")
    internet = [row for row in customers
                if all(row[name] in ("Yes", "No") for name in STREAMING)]
    print("  Compare internet customers with the same other services, contract and "
          "time as a customer, using the same weighting.")
    compare(group_accounts(internet, SERVICES), lambda _: has_streaming,
            "Customers without streaming", "Customers with streaming TV, movies or both")
    print("  Repeat within $10 monthly bill bands where both streaming choices occur.")
    compare(group_accounts(internet, SERVICES, bill_band=10), lambda _: has_streaming,
            "Customers without streaming", "Customers with streaming TV, movies or both")
    print("  Streaming customers left more often in both comparisons. Even within "
          "the same bill bands, streaming customers paid more on average, and far "
          "fewer accounts were comparable. These records cannot establish whether "
          "the add-ons or the higher monthly bill caused customers to leave.")


if __name__ == "__main__":
    main()
