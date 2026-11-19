"""Describe long-tenure churn and the association with paperless billing."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def churn_rate(customers):
    return sum(customer["churn"] == "Yes" for customer in customers) / len(customers)


def describe_long_tenure(customers):
    leavers = [
        c for c in customers
        if c["churn"] == "Yes" and isinstance(c["tenure"], (int, float))
        and c["tenure"] >= 36
    ]
    stayers = [
        c for c in customers
        if c["churn"] == "No" and isinstance(c["tenure"], (int, float))
        and c["tenure"] >= 48
    ]
    print("1. What separates long-tenure leavers from customers who stayed longer?")
    print(f"   {len(leavers):,} leavers with at least 3 years vs. "
          f"{len(stayers):,} active customers with at least 4 years.")
    print(f"   Median tenure was {median(c['tenure'] for c in leavers):g} months "
          f"for leavers and {median(c['tenure'] for c in stayers):g} for active customers.")
    traits = [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Two-year contract", "contract", "Two_year"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Electronic check payment", "paymentMethod", "Electronic_check"),
        ("Paperless billing", "paperlessBilling", "Yes"),
    ]
    print(f"   {'Customer characteristic':28} {'Leavers':>9} {'Active':>9}")
    for label, field, value in traits:
        shares = []
        for group in (leavers, stayers):
            known = [c[field] for c in group if c[field] not in ("?", "")]
            shares.append(sum(v == value for v in known) / len(known))
        print(f"   {label:28} {shares[0]:9.1%} {shares[1]:9.1%}")
    charges = [
        median(c["MonthlyCharges-"] for c in group
               if isinstance(c["MonthlyCharges-"], (int, float)))
        for group in (leavers, stayers)
    ]
    print(f"   {'Median monthly bill':28} ${charges[0]:8.2f} ${charges[1]:8.2f}")
    print("   Contract type stands out. For a limited-budget retention test, start")
    print("   with long-tenure customers who still have month-to-month contracts.")
    print("   The groups differ in tenure by design. Active customers could still leave.")


def billing_comparison(customers):
    """Weight both billing groups by the same mix of comparable customers."""
    strata = defaultdict(lambda: {"Yes": [], "No": []})
    billing = {"Yes": [], "No": []}
    for c in customers:
        method = c["paperlessBilling"]
        if method not in billing:
            continue
        billing[method].append(c)
        tenure, contract, payment = c["tenure"], c["contract"], c["paymentMethod"]
        if isinstance(tenure, (int, float)) and all(
            value not in ("?", "") for value in (contract, payment)
        ):
            tenure_band = sum(tenure >= boundary for boundary in (12, 36))
            strata[tenure_band, contract, payment][method].append(c)

    comparable = [groups for groups in strata.values() if all(groups.values())]
    weights = [sum(map(len, groups.values())) for groups in comparable]
    covered = sum(weights)
    print(f"     Observed churn: paperless {churn_rate(billing['Yes']):.1%} "
          f"(n={len(billing['Yes']):,}), paper billing {churn_rate(billing['No']):.1%} "
          f"(n={len(billing['No']):,}).")
    if covered:
        rates = [
            sum(weight * churn_rate(groups[method])
                for weight, groups in zip(weights, comparable)) / covered
            for method in ("Yes", "No")
        ]
        gap = 100 * (rates[0] - rates[1])
        print(f"     Adjusted churn: {rates[0]:.1%} paperless vs. {rates[1]:.1%} paper "
              f"({gap:+.1f} percentage points, {covered:,}/{len(customers):,} comparable).")
    else:
        print("     No comparable customers for an adjusted estimate.")


def describe_billing(customers):
    print("\n2. Does paperless billing increase churn risk in high-risk demographics?")
    baseline = churn_rate(customers)
    print(f"   Overall churn was {baseline:.1%}. Within the four groups defined")
    print("   by senior status and dependents, high risk means above that overall rate.")
    demographics = defaultdict(list)
    for c in customers:
        if c["SeniorCitizen"] in (0, 1) and c["dependents"] in ("Yes", "No"):
            demographics[c["SeniorCitizen"], c["dependents"]].append(c)
    for (senior, dependents), group in sorted(demographics.items(), reverse=True):
        rate = churn_rate(group)
        if rate > baseline:
            age = "Seniors" if senior else "Non-seniors"
            family = "with dependents" if dependents == "Yes" else "without dependents"
            print(f"   {age} {family} ({rate:.1%} overall churn)")
            billing_comparison(group)
    print("   Adjusted rates compare customers in the same tenure band (under 1 year,")
    print("   1 to under 3 years, or 3+ years), contract type, and payment method.")
    print("   These records show associations. They cannot establish whether changing")
    print("   a customer's billing preference would change their likelihood of leaving.")


def main():
    rows = iter(ezr.csv(str(DATA)))
    names = next(rows)
    customers = [
        dict(zip(names, row)) for row in rows
        if row[names.index("churn")] in ("Yes", "No")
    ]
    describe_long_tenure(customers)
    describe_billing(customers)


if __name__ == "__main__":
    main()
