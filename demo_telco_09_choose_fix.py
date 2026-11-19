"""Prioritize a retention discount and assess the evidence for a senior line offer."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "SeniorCitizen": {0: "non-seniors", 1: "senior citizens"},
    "gender": {"Female": "women", "Male": "men"},
    "partner": {"No": "customers without a partner", "Yes": "customers with a partner"},
    "dependents": {
        "No": "customers without dependents",
        "Yes": "customers with dependents",
    },
}


def discount_recommendation(customers):
    # Compare single demographic categories. A customer may appear in several
    # candidates, but the offer goes to just one category.
    candidates = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [
                row for row in customers
                if row[field] == value and row["MonthlyCharges-"] != "?"
            ]
            if not group:
                continue
            churned = sum(row["churn"] == "Yes" for row in group)
            cost = DISCOUNT * sum(row["MonthlyCharges-"] for row in group)
            candidates.append((churned / cost, label, len(group), churned, cost))

    _, label, size, churned, cost = max(candidates)
    print("10% monthly discount")
    print(f"Start with {label}. In the data, {churned:,} of {size:,} "
          f"({churned / size:.1%}) left. Discounting every bill in a group "
          f"this size would cost about ${cost:,.0f} for one month.")
    print("This group had the most recorded departures per dollar of discount "
          "among the age, gender, partner and dependent groups compared. "
          "That gives it the highest expected savings in customers per dollar "
          "if the offer prevents the same share of departures in each group.")
    print("The data contain no discount trial, so the number of customers "
          "the offer would actually keep is unknown.")


def senior_line_estimate(customers):
    eligible = [
        row for row in customers
        if row["SeniorCitizen"] == 1 and row["phoneService"] == "Yes"
        and row["multipleLines"] == "No"
    ]
    strata = defaultdict(lambda: {"No": [], "Yes": []})
    for row in customers:
        if row["SeniorCitizen"] != 1 or row["phoneService"] != "Yes":
            continue
        if any(row[field] == "?" for field in ("tenure", "contract", "internetService")):
            continue
        lines = row["multipleLines"]
        if lines in ("No", "Yes"):
            # Compare customers within their first year, second year, or later.
            tenure_band = min((max(row["tenure"], 1) - 1) // 12, 2)
            key = (row["contract"], row["internetService"], tenure_band)
            strata[key][lines].append(row["churn"] == "Yes")

    covered = departures = expected_with_lines = 0
    for groups in strata.values():
        single, multiple = groups["No"], groups["Yes"]
        if min(len(single), len(multiple)) < 5:
            continue
        covered += len(single)
        departures += sum(single)
        expected_with_lines += len(single) * sum(multiple) / len(multiple)

    print("\nFree additional phone line for seniors")
    if not covered:
        print("There are too few comparable seniors to estimate a difference.")
        return

    current = departures / covered
    comparison = expected_with_lines / covered
    difference = 100 * (comparison - current)
    direction = "higher" if difference >= 0 else "lower"
    print(f"Among {covered:,} of {len(eligible):,} seniors with one phone line, "
          f"{current:.1%} left. Seniors who already had multiple lines had an "
          f"adjusted churn rate of {comparison:.1%}, "
          f"{abs(difference):.1f} percentage points {direction}, after comparing "
          "customers with similar tenure, contract and internet service.")
    print("The churn improvement from giving away a line is unknown. "
          "The comparison measures existing line ownership, and a randomized "
          "offer to seniors with one line would measure the effect of the offer.")


def main():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    customers = []
    for values in rows:
        row = dict(zip(header, values))
        if row["churn"] in ("Yes", "No"):
            customers.append(row)

    discount_recommendation(customers)
    senior_line_estimate(customers)


if __name__ == "__main__":
    main()
