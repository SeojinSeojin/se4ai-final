"""Use historical customer comparisons to prioritize two retention offers."""

from statistics import mean

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SERVICES
from demo_telco_07_blame import (
    CHARGE, churn_difference, churned, estimate, monthly_bill, within_groups,
)


DEMOGRAPHICS = {
    "SeniorCitizen": {1: "Senior citizens", 0: "Non-seniors"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}
DISCOUNT = 0.10


def compare_discounts(rows):
    results = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [row for row in rows if row[field] == value]
            bill, outcome = within_groups(group, SERVICES, (monthly_bill, churned))
            if not any(bill):
                continue
            slope, margin = estimate(bill, outcome)
            average_discount = DISCOUNT * mean(map(monthly_bill, group))
            results.append((slope, margin, label, len(group), average_discount))

    print("Who should get the 10% monthly discount?")
    if not results:
        print("There are too few comparable bills to rank the groups.")
        return

    print("We rank demographic groups by estimated churn reduction per discount dollar, "
          "comparing customers with the same services, contract type and similar tenure.")
    for slope, margin, label, count, discount in sorted(results, reverse=True):
        change = churn_difference(-slope, margin, 100 * discount)
        print(f"- {label} ({count:,} records, average discount ${discount:.2f}/month) — "
              f"estimated churn change {change}.")

    slope, _, label, count, discount = max(results)
    if slope <= 0:
        print("None of the groups showed an estimated churn reduction from a lower bill.")
        return

    print(f"First group to test — {label.lower()}. "
          f"At the historical group size, the discount would cost "
          f"${count * discount:,.0f} per month if everyone received it.")
    print("The ranking assumes the relationship between price and churn stays constant "
          "over a 10% price cut. The records contain no discount experiment, so savings "
          "in churn and the best group are uncertain. Compare churn with a randomly "
          "selected group in the same demographic who keep their current price.")


def compare_senior_lines(rows):
    seniors = [row for row in rows if row["SeniorCitizen"] == 1
               and row["phoneService"] == "Yes" and row["multipleLines"] in ("No", "Yes")]
    print("\nWould a free additional line help seniors stay?")
    for value, label in (("No", "One line"), ("Yes", "Multiple lines")):
        group = [row for row in seniors if row["multipleLines"] == value]
        if group:
            print(f"- {label} — {mean(map(churned, group)):.1%} churn among {len(group):,} seniors.")

    services = [field for field in SERVICES if field != "multipleLines"]
    lines, bill, outcome = within_groups(
        seniors, services, (lambda row: row["multipleLines"] == "Yes", monthly_bill, churned)
    )
    if not any(lines):
        print("There are too few comparable seniors to estimate a difference.")
        return

    difference = churn_difference(*estimate(lines, outcome, [bill]))
    print(f"At a similar monthly bill, with the same other services and contract type "
          f"and similar tenure, having multiple lines was associated with {difference} "
          "in churn. A negative change means fewer customers left.")
    print("The comparison leaves open whether churn would fall or rise. "
          "The records do not show the effect of a free-line offer. The comparison "
          "uses existing line choices, and the effect of the offer also depends on uptake.")


def main():
    fields = (*SERVICES, "contract", "tenure", CHARGE)
    rows = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")
            and all(row[field] not in (None, "") for field in fields)]
    compare_discounts(rows)
    compare_senior_lines(rows)


if __name__ == "__main__":
    main()
