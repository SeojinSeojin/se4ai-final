"""Find the strongest single churn indicator and compare fiber with DSL."""

from bisect import bisect_left
from collections import Counter, defaultdict
from math import log2
from statistics import quantiles

from demo_telco_01_remember import DATA, read_customers, readable, tenure_band
from demo_telco_03_remember import churn_summary
from demo_telco_05_blame import CHURN
from demo_telco_06_blame import BILL
from demo_telco_07_blame import compare

INTERNET = "internetService"


def entropy(counts):
    shares = [count / counts.total() for count in counts.values() if count]
    return -sum(share * log2(share) for share in shares)


def churn_groups(customers, name):
    rows = [row for row in customers if row[name] is not None]
    groups = defaultdict(Counter)
    cutoffs = ()
    if name[0].isupper() and len(rows) > 1:
        cutoffs = quantiles([row[name] for row in rows], method="inclusive")
    for row in rows:
        value = row[name]
        if name == "tenure":
            value = tenure_band(value)
        elif cutoffs:
            value = bisect_left(cutoffs, value)
        groups[value][row[CHURN]] += 1
    return groups


def information_gain(groups):
    counts = Counter()
    for group in groups.values():
        counts.update(group)
    return entropy(counts) - sum(
        group.total() / counts.total() * entropy(group) for group in groups.values()
    )


def strongest_fact(customers):
    print("1. Which single fact tells us the most about who leaves?")
    if not customers:
        print("  No recorded churn outcomes.")
        return
    candidates = {
        name: churn_groups(customers, name)
        for name in customers[0] if name not in {CHURN, "customerID"}
    }
    winner = max(candidates, key=lambda name: information_gain(candidates[name]))
    label = {"contract": "Contract type", "tenure": "Time with the company"}.get(winner, winner)
    print(f"  {label} was the strongest single indicator in these records.")
    print("  We ranked customer details by how much each one reduced uncertainty about "
          "who left, using tenure bands and quartile groups for numeric fields.")
    for value, counts in sorted(candidates[winner].items(), key=lambda item: item[1]["Yes"],
                                reverse=True):
        print(f"    {readable(str(value))} — {churn_summary(counts)}")


def compare_internet(customers):
    print("\n2. Does faster internet reduce churn?")
    observed = churn_groups(customers, INTERNET)
    labels = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
    for service, counts in observed.items():
        print(f"  {labels.get(service, readable(service))} — {churn_summary(counts)}")

    groups = defaultdict(list)
    for row in customers:
        if row[INTERNET] in ("DSL", "Fiber_optic") and all(
            row[name] is not None for name in ("contract", "tenure", BILL)
        ):
            groups[row["contract"], tenure_band(row["tenure"])].append(row)
    matched, rates = compare(groups, lambda rows: (row[INTERNET] == "Fiber_optic" for row in rows))
    if matched:
        dsl, fiber, *_ = rates
        direction = "higher" if fiber > dsl else "lower" if fiber < dsl else "the same"
        print(f"  Fiber churn was {direction} when we compared the same mix of contract "
              f"types and tenure bands ({matched:,} customers in groups with both services).")
        print(f"  In that comparison, {fiber:.1%} of fiber customers left versus "
              f"{dsl:.1%} of DSL customers.")
    print("  The records show which service customers had. To find out whether a speed "
          "upgrade reduces churn, we would need to measure what happens after an upgrade.")


def main():
    customers = [row for _, row in read_customers(DATA) if row[CHURN] in ("Yes", "No")]
    strongest_fact(customers)
    compare_internet(customers)


if __name__ == "__main__":
    main()
