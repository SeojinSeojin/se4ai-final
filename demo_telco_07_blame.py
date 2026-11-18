"""Estimate churn differences for monthly bills and streaming add-ons."""

from collections import defaultdict
from math import sqrt
from statistics import mean

from demo_telco_01_remember import DATA, read_customers
from demo_telco_02_remember import MONTHLY, SERVICE_FLAGS
from demo_telco_05_blame import dot, orthogonal_basis, residual


STREAMING = ("streamingTV", "streamingMovies")
BUNDLE = ("internetService", "contract", *SERVICE_FLAGS)


def streaming(row):
    return any(row[field] == "Yes" for field in STREAMING)


def monthly_bill(row):
    return row[MONTHLY]


def churned(row):
    return row["churn"] == "Yes"


def comparisons(rows, fields, varies):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return [group for group in groups.values() if len({varies(row) for row in group}) > 1]


def within(groups, measure):
    values = []
    for group in groups:
        measured = [measure(row) for row in group]
        average = mean(measured)
        values.extend(value - average for value in measured)
    return values


def controls(groups):
    columns = [within(groups, lambda row, knot=knot: max(0, int(row["tenure"]) - knot))
               for knot in (0, 6, 12, 24, 48)]
    for field in ("paymentMethod", "paperlessBilling"):
        levels = sorted({row[field] for group in groups for row in group})
        columns.extend(within(groups, lambda row, level=level: row[field] == level)
                       for level in levels[1:])
    return columns


def estimate(groups, exposure, outcome, columns):
    basis = orthogonal_basis(columns)
    adjusted = residual(within(groups, exposure), basis)
    result = residual(within(groups, outcome), basis)
    weight = dot(adjusted, adjusted)
    slope = dot(adjusted, result) / weight
    margin = 1.96 * sqrt(sum((x * (y - slope * x)) ** 2
                             for x, y in zip(adjusted, result))) / weight
    return slope, margin


def report(label, estimate_and_margin, scale=100):
    slope, margin = estimate_and_margin
    print(f"  {label} {scale * slope:+.1f} percentage points "
          f"(95% interval {scale * (slope - margin):+.1f} to {scale * (slope + margin):+.1f}).")
    return abs(slope) > margin


def main():
    required = (*BUNDLE, "tenure", MONTHLY, "paymentMethod", "paperlessBilling")
    rows = [row for _, row in read_customers(DATA) if row["churn"] in {"Yes", "No"}
            and all(row[field] is not None for field in required)]

    print("1. How much does the monthly bill matter for customers with the same services?")
    groups = comparisons(rows, BUNDLE, monthly_bill)
    print(f"  Compared {sum(map(len, groups)):,} customers within identical recorded service "
          "bundles and contract types, allowing for tenure and billing preferences.")
    if not report("Churn difference per $5 higher monthly bill",
                  estimate(groups, monthly_bill, churned, controls(groups)), scale=500):
        print("  The data leave it unclear whether a higher bill goes with more or less churn.")

    print("\n2. Do streaming add-ons help retention once the higher bill is taken into account?")
    eligible = [row for row in rows if all(row[field] in {"Yes", "No"} for field in STREAMING)]
    base_bundle = tuple(field for field in BUNDLE if field not in STREAMING)
    groups = comparisons(eligible, base_bundle, streaming)
    columns = controls(groups)
    print(f"  Compared {sum(map(len, groups)):,} internet customers with either streaming add-on "
          "versus neither, within the same other services and contract type, allowing for "
          "tenure and billing preferences.")
    bill_gap, _ = estimate(groups, streaming, monthly_bill, columns)
    print(f"  Streaming customers paid ${abs(bill_gap):.2f} "
          f"{'more' if bill_gap >= 0 else 'less'} per month on average after those adjustments.")
    report("Churn difference including the bill gap", estimate(groups, streaming, churned, columns))
    if not report("Estimated churn difference at the same monthly bill",
                  estimate(groups, streaming, churned, [*columns, within(groups, monthly_bill)])):
        print("  After accounting for the monthly bill, the data leave streaming's retention "
              "benefit uncertain.")
    print("  The same-bill estimate assumes a straight-line relationship between price and churn. "
          "These comparisons cannot establish what a price change or streaming offer would do.")


if __name__ == "__main__":
    main()
