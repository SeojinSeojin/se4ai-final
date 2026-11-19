"""Compare discount targets and estimate the association with extra lines."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "gender": {"Female": "women", "Male": "men"},
    "SeniorCitizen": {0: "non-senior customers", 1: "senior citizens"},
    "partner": {"No": "customers without a partner", "Yes": "customers with a partner"},
    "dependents": {
        "No": "customers without dependents",
        "Yes": "customers with dependents",
    },
}


def load_customers():
    rows = ezr.csv(str(DATA))
    names = next(rows)
    for row in rows:
        customer = dict(zip(names, row))
        if customer["churn"] in {"Yes", "No"}:
            customer["churned"] = customer["churn"] == "Yes"
            yield customer


def discount_report(customers):
    # At equal rescue rates, revenue at risk per discount dollar ranks the
    # groups by the monthly revenue they could retain on a limited budget.
    groups = []
    for column, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            members = [
                c for c in customers
                if c[column] == value and isinstance(c["MonthlyCharges-"], (int, float))
            ]
            if not members:
                continue
            churned = [c for c in members if c["churned"]]
            bills = sum(c["MonthlyCharges-"] for c in members)
            at_risk = sum(c["MonthlyCharges-"] for c in churned)
            if bills > 0:
                groups.append((at_risk / bills, label, len(members), len(churned), bills, at_risk))

    print("1. Who should get the 10% monthly discount?")
    if not groups:
        print("   There are no usable demographic and billing records.")
        return
    groups.sort(reverse=True)
    share, label, count, churned, bills, at_risk = groups[0]
    print(f"   Start with {label}. In the data, {churned:,} of {count:,} "
          f"({churned / count:.1%}) left.")
    print(f"   At the recorded prices, discounting every bill in this group would cost "
          f"${bills * DISCOUNT:,.0f} per month while all are billed.")
    print(f"   Customers who left accounted for ${at_risk:,.0f} in monthly charges "
          f"({share:.1%} of the group's billed dollars).")
    print("   The ranking favors the most monthly revenue at risk per discount dollar.")
    print("   Share of monthly charges from customers who left, by group (groups overlap)")
    for group_share, group_label, *_ in groups:
        print(f"     {group_label.capitalize()}: {group_share:.1%}")
    print("   This assumes comparable response to the discount across groups. "
          "The data do not show how many customers the offer would retain. "
          "Use a randomized pilot to measure retention and compare it with the discount cost.")


def line_report(customers):
    # Standardize both rates to the mix of eligible one-line seniors in
    # strata where there are customers with and without extra lines.
    strata = defaultdict(lambda: {"No": [], "Yes": []})
    eligible = 0
    for c in customers:
        lines = c["multipleLines"]
        if c["SeniorCitizen"] != 1 or c["phoneService"] != "Yes" or lines not in {"No", "Yes"}:
            continue
        eligible += lines == "No"
        tenure = c["tenure"]
        if not isinstance(tenure, (int, float)) or any(
            c[column] in {"?", ""} for column in ("contract", "internetService")
        ):
            continue
        band = 0 if tenure <= 12 else 1 if tenure <= 36 else 2
        strata[c["contract"], c["internetService"], band][lines].append(c["churned"])

    covered = other_count = one_churns = 0
    weighted_multi_churns = 0.0
    for groups in strata.values():
        one_line, multiple = groups["No"], groups["Yes"]
        if one_line and multiple:
            covered += len(one_line)
            other_count += len(multiple)
            one_churns += sum(one_line)
            weighted_multi_churns += len(one_line) * sum(multiple) / len(multiple)

    print("\n2. Would a free additional line reduce senior churn?")
    if not covered:
        print("   There are too few comparable senior customers to estimate a difference.")
        return
    one_rate = one_churns / covered
    multi_rate = weighted_multi_churns / covered
    difference = (multi_rate - one_rate) * 100
    print(f"   Churn was {one_rate:.1%} for seniors with one line and {multi_rate:.1%} "
          f"for seniors with multiple lines after accounting for contract, internet "
          f"service and time as a customer.")
    print(f"   That is {abs(difference):.1f} percentage points "
          f"{'higher' if difference >= 0 else 'lower'} for the multiple-line group.")
    print(f"   The comparison covers {covered:,} of {eligible:,} one-line seniors "
          f"and uses {other_count:,} seniors with multiple lines.")
    print("   The effect of giving away a line is unknown. Customers chose their "
          "existing plans, and the data do not identify who received a free line. "
          "A randomized offer to one-line seniors would measure the actual improvement.")


if __name__ == "__main__":
    customers = list(load_customers())
    discount_report(customers)
    line_report(customers)
