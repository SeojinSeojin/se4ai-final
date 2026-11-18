"""Use historical churn to prioritize and size two retention pilots."""

import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEMOGRAPHICS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {"1": "Senior citizens", "0": "Non-seniors"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {
        "Yes": "Customers with dependents",
        "No": "Customers without dependents",
    },
}
DISCOUNT = Decimal("0.10")
SCENARIO_REDUCTION = 0.10


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {name: value.strip() for name, value in row.items() if not name.endswith("X")}
            for row in csv.DictReader(source)
            if row["churn"].strip() in {"Yes", "No"}
        ]


def churn_rate(customers):
    return sum(row["churn"] == "Yes" for row in customers) / len(customers)


def recommend_discount(customers):
    groups = defaultdict(list)
    for row in customers:
        if row["MonthlyCharges-"] in {"", "?"}:
            continue
        for field, labels in DEMOGRAPHICS.items():
            if row[field] in labels:
                groups[labels[row[field]]].append(row)

    results = []
    for label, members in groups.items():
        monthly_cost = sum(Decimal(row["MonthlyCharges-"]) for row in members) * DISCOUNT
        if monthly_cost <= 0:
            continue
        churners = sum(row["churn"] == "Yes" for row in members)
        saves = churners * SCENARIO_REDUCTION
        results.append((saves * 1000 / float(monthly_cost), label, len(members),
                        churners / len(members), monthly_cost, saves))

    results.sort(reverse=True)
    print("1. Who should receive the 10% monthly discount?")
    _, winner, size, rate, cost, saves = results[0]
    print(f"Start with {winner.lower()}. They had {rate:.1%} historical churn.")
    print("I compared one demographic characteristic at a time and ranked groups")
    print("by projected customers retained per dollar of monthly discount cost.")
    print("The illustration assumes the discount prevents 10% of the departures")
    print("that would otherwise occur in each group over the same observation period.")
    print("The customer records do not measure how people respond to a discount.")
    print()
    print(f"{'Demographic':<31} {'Churn':>7} {'Monthly cost':>14} {'Saves/$1k':>11}")
    for efficiency, label, _, group_rate, monthly_cost, _ in results:
        bill = f"${monthly_cost:,.2f}"
        print(f"{label:<31} {group_rate:>7.1%} {bill:>14} {efficiency:>11.2f}")
    print()
    print(f"At the recorded prices, covering a group the size of the {size:,} historical")
    print(f"customers in this segment would cost ${cost:,.2f} per month and retain")
    print(f"about {saves:.0f} customers under that assumption. 'Saves/$1k' scales")
    print("those projected saves by the monthly discount bill; it is not a monthly churn rate.")
    print("For a smaller budget, randomly offer the discount to some active customers")
    print("in this segment and compare their churn with a group receiving the usual price.")


def assess_additional_line(customers):
    seniors = [row for row in customers if row["SeniorCitizen"] == "1"]
    by_service = defaultdict(list)
    strata = defaultdict(lambda: defaultdict(list))
    for row in seniors:
        lines = row["multipleLines"]
        if row["phoneService"] != "Yes" or lines not in {"Yes", "No"}:
            continue
        by_service[lines].append(row)
        if row["tenure"] in {"", "?"} or any(
            row[field] in {"", "?"} for field in ("contract", "internetService")
        ):
            continue
        months = int(row["tenure"])
        tenure_band = sum(months >= cutoff for cutoff in (12, 24, 48))
        strata[row["contract"], row["internetService"], tenure_band][lines].append(row)

    eligible = by_service["No"]
    with_multiple = by_service["Yes"]
    print("\n2. How much could a free additional line reduce senior churn?")
    print(f"Among seniors with phone service, {churn_rate(eligible):.1%} of the")
    print(f"{len(eligible):,} with one line churned, compared with")
    print(f"{churn_rate(with_multiple):.1%} of the {len(with_multiple):,} with multiple lines.")

    comparable = 0
    one_line_churn = 0.0
    multiple_line_churn = 0.0
    for groups in strata.values():
        one_line, multiple_lines = groups["No"], groups["Yes"]
        if min(len(one_line), len(multiple_lines)) < 5:
            continue
        weight = len(one_line)
        comparable += weight
        one_line_churn += weight * churn_rate(one_line)
        multiple_line_churn += weight * churn_rate(multiple_lines)

    if comparable:
        baseline = one_line_churn / comparable
        comparison = multiple_line_churn / comparable
        difference = comparison - baseline
        direction = "higher" if difference >= 0 else "lower"
        print(f"Comparing customers with similar tenure, contract and internet service")
        print(f"covered {comparable:,} of the {len(eligible):,} one-line seniors.")
        print(f"Churn was {baseline:.1%} for those one-line seniors and {comparison:.1%}")
        print(f"for seniors with multiple lines after weighting to the same customer mix,")
        print(f"or {abs(difference) * 100:.1f} percentage points {direction} with multiple lines.")
    print("These records track lines customers already had. The churn improvement")
    print("from offering a free line is unknown. To measure it, randomly offer")
    print("the free line to some active seniors with one line and compare their")
    print("churn with eligible seniors who receive the usual plan.")


def main():
    customers = read_customers()
    recommend_discount(customers)
    assess_additional_line(customers)


if __name__ == "__main__":
    main()
