"""Compare monthly bills and streaming add-ons with observed customer churn."""

from collections import defaultdict
from math import sqrt
from statistics import mean

from demo_telco_01_remember import DATA, SERVICES, customers, tenure_band
from demo_telco_02_remember import MONTHLY
from demo_telco_05_blame import basis_for, dot, residual
from demo_telco_06_blame import left

STREAMING = ("streamingTV", "streamingMovies")


def within_groups(rows, fields, exposure):
    groups = defaultdict(list)
    for row in rows:
        key = (*(row[field] for field in fields), row["contract"],
               tenure_band(int(row["tenure"])))
        groups[key].append((exposure(row), row[MONTHLY], left(row)))

    columns = ([], [], [])
    for group in groups.values():
        if len({record[0] for record in group}) < 2:
            continue
        for column, values in zip(columns, zip(*group)):
            average = mean(values)
            column.extend(value - average for value in values)
    return columns


def estimate(exposure, outcome, controls=()):
    controls = basis_for(controls)
    weights = residual(exposure, controls)
    squared = dot(weights, weights)
    difference = dot(weights, outcome) / squared
    errors = residual(outcome, basis_for([exposure], controls))
    margin = 1.96 * sqrt(sum((w * e) ** 2 for w, e in zip(weights, errors))) / squared
    return difference, margin


def churn_difference(exposure, churn, controls=()):
    change, margin = estimate(exposure, churn, controls)
    return (f"{100 * change:+.1f} percentage points "
            f"(95% interval {100 * (change - margin):+.1f} to "
            f"{100 * (change + margin):+.1f})")


def main():
    required = (*SERVICES, "contract", "tenure", MONTHLY)
    rows = [row for _, row in customers(DATA) if row["churn"] in {"Yes", "No"}
            and all(row[field] is not None for field in required)]
    bills, _, churn = within_groups(rows, SERVICES, lambda row: row[MONTHLY])

    print("1. Does paying more for the same services go with higher churn?")
    print(f"Among {len(bills):,} customers compared within the same service package,")
    print("contract type and time-as-a-customer group, a $1 higher monthly bill")
    print(f"was associated with a churn difference of {churn_difference(bills, churn)}.")
    print("The interval includes both a decrease and an increase in churn.")

    internet = [row for row in rows if row["internetService"] in {"DSL", "Fiber_optic"}]
    other_services = [field for field in SERVICES if field not in STREAMING]
    streaming, bills, churn = within_groups(
        internet, other_services, lambda row: any(row[field] == "Yes" for field in STREAMING)
    )
    bill_change, _ = estimate(streaming, bills)
    print("\n2. Do streaming add-ons help customers stay?")
    print(f"Compared {len(streaming):,} internet customers with similar time as a customer")
    print("and the same contract type and other services. Customers with streaming TV,")
    print(f"movies, or both paid an estimated ${bill_change:.2f} more per month than those with neither.")
    print(f"  Churn difference with streaming: {churn_difference(streaming, churn)}.")
    print(f"  At the same monthly bill: {churn_difference(streaming, churn, [bills])}.")
    print("Streaming customers left more often overall in this comparison. At a similar")
    print("bill, any retention benefit is uncertain. These records cannot establish")
    print("whether the extra charge itself drove customers away.")


if __name__ == "__main__":
    main()
