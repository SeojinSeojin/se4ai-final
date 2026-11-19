"""Compare long-tenure customers and estimate churn gaps by billing choice."""

from math import sqrt
from statistics import NormalDist

from demo_marketing_05_blame import profile
from demo_telco_01_remember import read_customers
from demo_telco_02_remember import MONTHLY_CHARGES
from demo_telco_03_remember import churn_by, show_rate
from demo_telco_05_blame import PAYMENT, controls, extend_basis, residual

BILLING = "paperlessBilling"


def show_long_tenure(customers):
    print("What separates customers who leave after several years from those who stay longer?")
    left = [c for c in customers if c["churn"] == "Yes" and 36 <= c["tenure"] < 60]
    stayed = [c for c in customers if c["churn"] == "No" and c["tenure"] >= 60]
    print(f"  Left after 3 to under 5 years ({len(left):,}) vs"
          f" stayed at least 5 years ({len(stayed):,}).")
    profile((left, stayed), MONTHLY_CHARGES, "Median monthly bill in dollars, rounded")
    for field, value, label in (
        ("contract", "Month_to_month", "On month-to-month contracts"),
        ("contract", "Two_year", "On two-year contracts"),
        ("internetService", "Fiber_optic", "Had fiber internet"),
        ("techSupport", "No", "Had internet service without tech support"),
        ("onlineSecurity", "No", "Had internet service without online security"),
    ):
        groups = [
            [{field: int(c[field] == value)} for c in group if c[field] is not None]
            for group in (left, stayed)
        ]
        profile(groups, field, label, share=True)

    rates = churn_by((c for c in customers if 36 <= c["tenure"] < 60), "contract")
    print("  Among all customers with 3 to under 5 years of tenure:")
    for contract, label in (("Month_to_month", "Month-to-month contracts"),
                            ("Two_year", "Two-year contracts")):
        if contract in rates:
            show_rate(label, rates[contract])


def show_billing(customers):
    print("\nDoes paperless billing increase churn risk among high-risk demographics?")
    print("  We examine two groups with above-average churn. Customers can be in both.")
    overall = sum(c["churn"] == "Yes" for c in customers) / len(customers)
    print(f"  Company-wide churn was {overall:.1%}.")
    for label, group in (
        ("Senior citizens", [c for c in customers if c["SeniorCitizen"] == 1]),
        ("Customers with neither a partner nor dependents",
         [c for c in customers if c["partner"] == c["dependents"] == "No"]),
    ):
        departed = sum(c["churn"] == "Yes" for c in group)
        show_rate(label, (departed / len(group), departed, len(group)))
        rows = [c for c in group if c[BILLING] in ("Yes", "No")]
        rates = churn_by(rows, BILLING)
        for value, billing_label in (("Yes", "Paperless billing"), ("No", "Paper billing")):
            if value in rates:
                show_rate(f"  {billing_label}", rates[value])

        covariates = [{k: v for k, v in c.items() if k not in (BILLING, "TotalCharges-")}
                      for c in rows]
        if len(rates) < 2:
            print("    Too few billing options represented to estimate a gap.")
            continue
        basis = extend_basis([], controls(covariates))
        payments = sorted({c[PAYMENT] for c in rows}, key=str)
        extend_basis(basis, ([float(c[PAYMENT] == method) for c in rows]
                             for method in payments[1:]))
        billing = [float(c[BILLING] == "Yes") for c in rows]
        outcome = [float(c["churn"] == "Yes") for c in rows]
        remaining = residual(billing, basis)
        variation = sum(x * x for x in remaining)
        if variation < 1e-16:
            print("    Too little independent variation to estimate a gap.")
            continue
        gap = sum(x * y for x, y in zip(remaining, outcome)) / variation
        errors = residual(outcome, extend_basis(basis, [billing]))
        margin = NormalDist().inv_cdf(0.975) * sqrt(
            sum((x * error) ** 2 for x, error in zip(remaining, errors))
        ) / variation
        assessment = ("higher" if gap > margin else "lower" if gap < -margin
                      else "unclear whether churn was higher or lower")
        print(f"    Adjusted result: {assessment} ({100 * gap:+.1f} percentage points,"
              f" 95% interval {100 * (gap - margin):+.1f} to {100 * (gap + margin):+.1f}).")

    print("  Adjusted comparisons account for tenure, contracts, services, monthly charges,")
    print("  payment method and recorded demographics. These records can show an association.")
    print("  Whether switching customers to paper billing would reduce churn remains unknown.")


def main():
    customers = [c for c in read_customers() if c["churn"] in ("Yes", "No")]
    show_long_tenure([c for c in customers if c["tenure"] is not None])
    show_billing(customers)


if __name__ == "__main__":
    main()
