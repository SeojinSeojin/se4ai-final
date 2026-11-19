"""Describe long-tenure churn and compare billing within a high-risk group."""

from collections import defaultdict
from statistics import median

import ezr


DATA = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILLING = ("Yes", "No")


def share(rows, field, value):
    known = [row[field] for row in rows if row[field] != "?"]
    return sum(item == value for item in known) / len(known)


def long_tenure(rows):
    left = [
        row for row in rows
        if row["tenure"] != "?" and 36 <= row["tenure"] < 60 and row["churn"] == "Yes"
    ]
    stayed = [
        row for row in rows
        if row["tenure"] != "?" and row["tenure"] >= 60 and row["churn"] == "No"
    ]
    print("1. What separates customers who leave after several years?")
    print(f"   {len(left):,} left after 3 to under 5 years. "
          f"{len(stayed):,} were still customers after 5 or more years.")
    comparisons = [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Paid by electronic check", "paymentMethod", "Electronic_check"),
        ("Paperless billing", "paperlessBilling", "Yes"),
    ]
    print("   Share of each group (left vs. stayed), excluding missing values:")
    for label, field, value in comparisons:
        print(f"   {label}: {share(left, field, value):.1%} vs. "
              f"{share(stayed, field, value):.1%}")
    left_charge, stayed_charge = (
        median(row["MonthlyCharges-"] for row in group if row["MonthlyCharges-"] != "?")
        for group in (left, stayed)
    )
    print(f"   Typical monthly bill (median): ${left_charge:.2f} vs. ${stayed_charge:.2f}.")
    print("   The groups differ in tenure by design. These are clues about whom to "
          "contact, and the comparison cannot tell us why they left.")


def billing_comparison(rows):
    known = [row for row in rows if row["churn"] in BILLING]
    demographic = ("SeniorCitizen", "partner", "dependents")
    eligible = [row for row in known if all(row[field] != "?" for field in demographic)]
    high_risk = [
        row for row in eligible
        if (row["SeniorCitizen"], row["partner"], row["dependents"]) == (1, "No", "No")
    ]
    print("\n2. Is paperless billing linked to churn in a high-risk demographic?")
    print("   High-risk group used here: seniors without a partner or dependents.")
    print(f"   Churn was {share(high_risk, 'churn', 'Yes'):.1%} among these "
          f"{len(high_risk):,} customers, versus "
          f"{share(eligible, 'churn', 'Yes'):.1%} across customers with known demographics.")

    strata = defaultdict(lambda: {billing: [] for billing in BILLING})
    for row in high_risk:
        if row["paperlessBilling"] in BILLING and "?" not in (row["contract"], row["tenure"]):
            # Compare customers on the same contract type and in the same tenure band.
            key = row["contract"], row["tenure"] // 12
            strata[key][row["paperlessBilling"]].append(row["churn"] == "Yes")

    for billing, label in zip(BILLING, ("Paperless", "Paper")):
        outcomes = [churn for groups in strata.values() for churn in groups[billing]]
        print(f"   {label} billing: {sum(outcomes)}/{len(outcomes)} churned "
              f"({sum(outcomes) / len(outcomes):.1%}).")

    comparable = [groups for groups in strata.values() if all(groups.values())]
    total = sum(sum(map(len, groups.values())) for groups in comparable)
    if total:
        rates = {}
        for billing in BILLING:
            rates[billing] = sum(
                sum(map(len, groups.values())) * sum(groups[billing]) / len(groups[billing])
                for groups in comparable
            ) / total
        difference = (rates["Yes"] - rates["No"]) * 100
        print(f"   On a common mix of contract types and one-year tenure bands "
              f"({total:,} customers in groups with both billing options), churn was "
              f"{rates['Yes']:.1%} for paperless and {rates['No']:.1%} for paper "
              f"({difference:+.1f} percentage points for paperless).")
    print("   Customers chose their billing option. This comparison cannot establish "
          "whether switching billing would change churn.")


def main():
    # The source uses a lowercase tenure header. ezr.csv still reads its values as numbers.
    source = ezr.csv(DATA)
    names = next(source)
    rows = [dict(zip(names, row)) for row in source]
    long_tenure(rows)
    billing_comparison(rows)


if __name__ == "__main__":
    main()
