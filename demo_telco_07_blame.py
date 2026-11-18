"""Compare churn within service bundles and examine streaming and monthly bills."""

from collections import defaultdict
from math import sqrt, sumprod
from pathlib import Path
from statistics import mean

import ezr
from demo_telco_05_blame import orthogonal_basis, residual

SERVICES = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
)
STREAMING = ("streamingTV", "streamingMovies")
BILL = "MonthlyCharges-"


def within_bundles(rows, fields):
    """Return a function that subtracts each bundle's average from a vector."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[tuple(row[field] for field in fields)].append(i)

    def center(values):
        centered = [0.0] * len(rows)
        for group in groups.values():
            average = mean(values[i] for i in group)
            for i in group:
                centered[i] = values[i] - average
        return centered

    return center


def estimate(predictor, outcome, controls):
    """Fit a partial slope and calculate a robust 95% confidence interval."""
    basis = orthogonal_basis(controls)
    x = residual(predictor, basis)
    y = residual(outcome, basis)
    variation = sumprod(x, x)
    slope = sumprod(x, y) / variation
    margin = 1.96 * sqrt(sum((a * (b - slope * a)) ** 2
                             for a, b in zip(x, y))) / variation
    return slope, slope - margin, slope + margin


def churn_gap(label, result):
    slope, low, high = (100 * value for value in result)
    print(f"  {label} — {slope:+.1f} percentage points in churn "
          f"(95% confidence interval {low:+.1f} to {high:+.1f}).")


def comparisons(rows, bundle_fields):
    center = within_bundles(rows, bundle_fields)
    tenure = [row["tenure"] for row in rows]
    # Allow churn to vary nonlinearly with time as a customer.
    controls = [center(tenure), center([months ** 2 for months in tenure])]
    churn = center([row["churn"] == "Yes" for row in rows])
    bill = center([row[BILL] / 10 for row in rows])
    return center, controls, churn, bill


def main():
    path = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    fields = SERVICES + STREAMING + ("contract", "tenure", BILL, "churn")
    rows = [dict(zip(source.names, row)) for row in source.rows]
    rows = [row for row in rows if row["churn"] in ("Yes", "No")
            and all(row[field] not in ("?", "") for field in fields)]

    print("How much does the monthly bill matter for customers with the same services?")
    _, controls, churn, bill = comparisons(rows, SERVICES + STREAMING + ("contract",))
    print(f"  Compared {len(rows):,} customer records, using differences within identical "
          "service bundles and contract types and accounting for time as a customer.")
    churn_gap("Each $10 higher monthly bill", estimate(bill, churn, controls))
    print("  The estimate is too uncertain to tell whether higher bills are linked to "
          "more or less churn among these customers.")

    print("\nDo streaming add-ons help customers stay, and how does the bill factor in?")
    internet = [row for row in rows if all(row[field] in ("Yes", "No") for field in STREAMING)]
    center, controls, churn, bill = comparisons(internet, SERVICES + ("contract",))
    print(f"  Compared {len(internet):,} internet customer records with the same other "
          "services and contract type, accounting for time as a customer.")
    counts = [sum(row[field] == "Yes" for field in STREAMING) for row in internet]
    indicators = [center([count == n for count in counts]) for n in (1, 2)]
    labels = ("Streaming TV or movies alone", "Streaming TV and movies together")
    for label, add_on, other in zip(labels, indicators, reversed(indicators)):
        adjusted = controls + [other]
        premium = 10 * estimate(add_on, bill, adjusted)[0]
        print(f"  {label} versus neither — "
              f"an estimated ${premium:.2f} more per month.")
        churn_gap("Including the usual difference in monthly bills", estimate(add_on, churn, adjusted))
        churn_gap("Comparing at the same monthly bill", estimate(add_on, churn, adjusted + [bill]))

    print("  Customers with streaming left more often at the bills they typically paid. "
          "The gaps did not shrink when comparing at the same bill, but those estimates "
          "are imprecise. The data give no clear evidence of a retention benefit or "
          "that the higher bill explains the extra churn.")

    print("\nThese comparisons use observed customer records. They cannot establish "
          "whether a price change or a streaming offer would make customers stay.")


if __name__ == "__main__":
    main()
