"""Estimate how monthly bills and streaming add-ons relate to recorded churn."""

from collections import defaultdict
from math import sqrt
from statistics import NormalDist, mean

from demo_telco_01_remember import SERVICE_FIELDS, read_customers
from demo_telco_02_remember import MONTHLY_CHARGES
from demo_telco_05_blame import PAYMENT, controls, extend_basis, residual

STREAMING = ("streamingTV", "streamingMovies")
SERVICES = ("internetService", *SERVICE_FIELDS)
CONTEXT = ("tenure", "contract", PAYMENT, "paperlessBilling", "gender",
           "SeniorCitizen", "partner", "dependents")
CRITICAL = NormalDist().inv_cdf(0.975)


def compare(customers, services, exposure, include_bill=False):
    """Fit a linear comparison using only variation within identical service bundles."""
    bundles = defaultdict(list)
    for customer in customers:
        bundles[tuple(customer[field] for field in services)].append(customer)
    groups = [rows for rows in bundles.values() if len({exposure(c) for c in rows}) > 1]
    rows = [c for group in groups for c in group]

    def within(values):
        values = iter(values)
        centered = []
        for group in groups:
            segment = [next(values) for _ in group]
            average = mean(segment)
            centered.extend(value - average for value in segment)
        return centered

    if not rows:
        return 0, None, None

    fields = (*CONTEXT, MONTHLY_CHARGES) if include_bill else CONTEXT
    # The shared control builder skips paymentMethod, so give it a symbolic alias.
    covariates = [{("payment" if field == PAYMENT else field): c[field] for field in fields}
                  for c in rows]
    basis = extend_basis([], (within(column) for column in controls(covariates)))
    treatment = residual(within(exposure(c) for c in rows), basis)
    variation = sum(x * x for x in treatment)
    if variation < 1e-16:
        return len(rows), None, None

    def estimate(outcome):
        adjusted = residual(within(outcome), basis)
        gap = sum(x * y for x, y in zip(treatment, adjusted)) / variation
        margin = CRITICAL * sqrt(sum(
            (x * (y - gap * x)) ** 2 for x, y in zip(treatment, adjusted)
        )) / variation
        return gap, margin

    return (len(rows), estimate(c["churn"] == "Yes" for c in rows),
            estimate(c[MONTHLY_CHARGES] for c in rows))


def show_churn(label, result):
    if result is None:
        print(f"  {label}. Too little variation to estimate a churn difference.")
        return
    gap, margin = result
    print(f"  {label}, the estimated churn difference was {round(100 * gap, 1) or 0.0:+.1f}"
          f" percentage points (95% interval {100 * (gap - margin):+.1f} to"
          f" {100 * (gap + margin):+.1f}).")


def main():
    customers = [c for c in read_customers()
                 if c["churn"] in ("Yes", "No")
                 and all(c[field] is not None for field in (*SERVICES, MONTHLY_CHARGES))]
    count, churn, _ = compare(customers, SERVICES, lambda c: c[MONTHLY_CHARGES] / 10)
    print("How much do monthly charges matter for customers with the same services?")
    print(f"  Compared {count:,} customers in identical service bundles with varying bills.")
    show_churn("For each $10 more per month", churn)
    if churn is not None and abs(churn[0]) <= churn[1]:
        print("  The range includes both higher and lower churn, so the price effect is unclear.")

    internet = [c for c in customers if all(c[field] in ("Yes", "No") for field in STREAMING)]
    other_services = tuple(field for field in SERVICES if field not in STREAMING)

    def has_streaming(customer):
        return any(customer[field] == "Yes" for field in STREAMING)

    count, churn, bill = compare(internet, other_services, has_streaming)
    _, same_bill, _ = compare(internet, other_services, has_streaming, include_bill=True)
    print("\nDo streaming add-ons help customers stay, even with a higher bill?")
    print(f"  Compared {count:,} internet customers with the same other services.")
    if bill is not None:
        print(f"  Customers with streaming TV, movies, or both paid ${bill[0]:.2f} more"
              " per month on average after adjustment.")
    show_churn("With streaming vs. without, including any bill difference", churn)
    show_churn("With streaming vs. without, after accounting for the monthly bill", same_bill)
    if (churn is not None and same_bill is not None
            and churn[0] > churn[1] and abs(same_bill[0]) <= same_bill[1]):
        print("  The higher churn among streaming customers disappears in the estimate"
              " once monthly bills are taken into account.")
    print("  Comparisons account for contract, tenure, billing, payment method and demographics.")
    print("  The records show associations. They cannot tell us what would happen"
          " if we lowered prices or added streaming.")


if __name__ == "__main__":
    main()
