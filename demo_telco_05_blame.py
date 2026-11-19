"""Profile fiber departures and estimate adjusted churn gaps by payment method."""

from math import sqrt
from operator import mul
from statistics import NormalDist, quantiles

from demo_marketing_05_blame import profile
from demo_telco_01_remember import read_customers, readable
from demo_telco_03_remember import churn_by, show_rate

PAYMENT = "paymentMethod"
BASELINE = "Bank_transfer_(automatic)"


def show_fiber(customers):
    print("What do fiber customers who leave tend to have in common?")
    fiber = [c for c in customers if c["internetService"] == "Fiber_optic"]
    if fiber:
        show_rate("Fiber customers overall", churn_by(fiber, "internetService")["Fiber_optic"])
    left, stayed = ([c for c in fiber if c["churn"] == status] for status in ("Yes", "No"))
    if not left or not stayed:
        print("  Too few records to compare fiber customers who left and stayed.")
        return

    print("  Fiber customers who left tended to be newer, on month-to-month contracts,")
    print("  and without online security or tech support add-ons.")
    print(f"  Fiber customers who left ({len(left):,}) vs those who stayed ({len(stayed):,})")
    profile((left, stayed), "tenure", "Median months as a customer")
    for field, value, label in (
        ("contract", "Month_to_month", "On month-to-month contracts"),
        ("onlineSecurity", "No", "Had no online security add-on"),
        ("techSupport", "No", "Had no tech support add-on"),
        (PAYMENT, "Electronic_check", "Paid by electronic check"),
    ):
        groups = [
            [{field: int(c[field] == value)} for c in group if c[field] is not None]
            for group in (left, stayed)
        ]
        profile(groups, field, label, share=True)


def controls(customers):
    """Use indicators for categories and piecewise linear terms for continuous fields."""
    yield [1.0] * len(customers)
    for field in customers[0]:
        if field in ("customerID", "churn", PAYMENT):
            continue
        values = [c[field] for c in customers]
        if field != "tenure" and (not field[0].isupper() or field == "SeniorCitizen"):
            levels = sorted(set(values), key=str)
            for level in levels[1:]:
                yield [float(value == level) for value in values]
            continue
        known = [value for value in values if value is not None]
        if not known:
            continue
        low, high = min(known), max(known)
        if high > low:
            knots = [low, *quantiles(known, n=4, method="inclusive")]
            for knot in sorted(set(knots)):
                yield [max(0, value - knot) / (high - low) if value is not None else 0.0
                       for value in values]
        if len(known) < len(values):
            yield [float(value is None) for value in values]


def residual(values, basis):
    for axis in basis:
        projection = sum(map(mul, values, axis))
        values = [value - projection * direction for value, direction in zip(values, axis)]
    return values


def extend_basis(basis, columns):
    for column in columns:
        remainder = residual(column, basis)
        length = sqrt(sum(map(mul, remainder, remainder)))
        if length > 1e-8:
            basis.append([value / length for value in remainder])
    return basis


def show_payment(customers):
    print("\nDoes payment method influence churn after accounting for other factors?")
    customers = [c for c in customers if c[PAYMENT] is not None]
    rates = churn_by(customers, PAYMENT)
    if BASELINE not in rates or len(rates) < 2:
        print("  Too few payment methods with known records to make a comparison.")
        return
    methods = {
        method: [float(c[PAYMENT] == method) for c in customers]
        for method in sorted(rates) if method != BASELINE
    }
    outcome = [float(c["churn"] == "Yes") for c in customers]
    basis = extend_basis([], controls(customers))
    full_basis = extend_basis(basis.copy(), methods.values())
    errors = residual(outcome, full_basis)
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(methods)))

    print(f"  Adjusted comparisons use {len(customers):,} customers across all service types.")
    print("  The model accounts for all other recorded customer characteristics,")
    print("  including contract, services, tenure and charges. Customer IDs are excluded.")
    print(f"  Compared with {readable(BASELINE).lower()}, estimated churn was:")
    clear_gaps = []
    for method, column in methods.items():
        peers = extend_basis(basis.copy(), (v for key, v in methods.items() if key != method))
        remaining = residual(column, peers)
        variation = sum(map(mul, remaining, remaining))
        if variation < 1e-16:
            print(f"    {readable(method)} — too little independent variation to estimate a gap.")
            continue
        gap = 100 * sum(map(mul, outcome, remaining)) / variation
        # Robust standard error for a linear probability model using partial regression.
        standard_error = sqrt(sum((x * e) ** 2 for x, e in zip(remaining, errors))) / variation
        margin = 100 * critical * standard_error
        print(f"    {readable(method)} — {gap:+.1f} percentage points"
              f" (interval {gap - margin:+.1f} to {gap + margin:+.1f}).")
        if abs(gap) > margin:
            clear_gaps.append(readable(method))
    print("  The intervals use a 95% confidence level across all comparisons.")
    if clear_gaps:
        print(f"  A clear difference remains for {', '.join(clear_gaps).lower()}.")
    else:
        print("  None of the estimated differences is clear enough to rule out zero.")
    print("  These records cannot establish whether switching how customers pay would change churn.")


def main():
    customers = [c for c in read_customers() if c["churn"] in ("Yes", "No")]
    show_fiber(customers)
    show_payment(customers)


if __name__ == "__main__":
    main()
