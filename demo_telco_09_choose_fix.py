"""Use historical churn to prioritize two retention offers."""
from statistics import mean

from demo_telco_01_remember import DATA, SERVICES, customers
from demo_telco_02_remember import MONTHLY
from demo_telco_06_blame import left
from demo_telco_07_blame import estimate, within_groups
from demo_telco_08_blame import groups_for

DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "With a partner", "No": "Without a partner"},
    "dependents": {"Yes": "With dependents", "No": "Without dependents"},
}
DISCOUNT = 0.10


def discount_offer(rows):
    results = []
    for field, labels in DEMOGRAPHICS.items():
        for value, group in groups_for(rows, lambda row: row[field]).items():
            if value not in labels:
                continue
            bills, _, churn = within_groups(group, SERVICES, lambda row: row[MONTHLY])
            if not any(bills):
                continue
            slope, margin = estimate(bills, churn)
            cost = DISCOUNT * sum(row[MONTHLY] for row in group)
            results.append((slope, labels[value], len(group), cost, margin))

    results.sort(reverse=True)
    print("1. Who should get the 10% monthly discount?")
    print("We ranked eight demographic groups by estimated churn reduction per dollar.")
    print("Within each group we compared customers with the same services, contract type")
    print("and similar tenure, then applied the estimated price relationship to a 10% bill cut.")
    print(f"  {'Demographic':<22} {'Customers':>9} {'Monthly cost':>13} {'Fewer departures*':>18}")
    for slope, label, count, cost, _ in results:
        print(f"  {label:<22} {count:>9,} ${cost:>12,.0f} {slope * cost:>+17.0f}")

    slope, label, count, cost, margin = results[0]
    print(f"Start with a small trial for {label.lower()}. Offering the discount to all")
    print(f"{count:,} would cost ${cost:,.0f} per month. The model estimates a")
    print(f"{100 * slope * cost / count:.1f}-percentage-point drop in churn")
    print(f"(95% interval {100 * (slope - margin) * cost / count:+.1f} to "
          f"{100 * (slope + margin) * cost / count:+.1f} points of reduction).")
    print("*Model estimates over the dataset's churn window. Negative values mean more departures.")
    print("The groups overlap. The records contain no discount trial, and the price")
    print("comparison assumes today's price differences approximate the effect of a discount.")


def senior_offer(rows):
    seniors = [row for row in rows if row["SeniorCitizen"] == 1]
    phone = [row for row in seniors if row["phoneService"] == "Yes"
             and row["multipleLines"] in {"Yes", "No"}]
    eligible = [row for row in phone if row["multipleLines"] == "No"]
    other_services = [field for field in SERVICES if field != "multipleLines"]
    lines, bills, churn = within_groups(
        phone, other_services, lambda row: row["multipleLines"] == "Yes"
    )
    # Hold the monthly bill fixed to approximate an additional line at no charge.
    change, margin = estimate(lines, churn, [bills])
    baseline = mean(map(left, eligible))
    print("\n2. Would a free additional line help retain senior customers?")
    print(f"Churn among the {len(eligible):,} seniors with one line was {baseline:.1%}.")
    print(f"Comparing {len(churn):,} seniors with similar tenure and the same contract")
    print("type and other services, at the same monthly bill, an extra line was")
    print(f"associated with a {100 * change:+.1f}-percentage-point change in churn")
    print(f"(95% interval {100 * (change - margin):+.1f} to {100 * (change + margin):+.1f} points).")
    print(f"The estimate takes eligible seniors from {baseline:.1%} to {baseline + change:.1%}.")
    print(f"Across all seniors, that is a {100 * change * len(eligible) / len(seniors):+.1f}-point")
    print("change assuming everyone eligible adds a line and everyone else is unaffected.")
    print("The records leave open whether the free line would reduce churn or increase it.")


def main():
    required = (*SERVICES, "contract", "tenure", MONTHLY)
    rows = [row for _, row in customers(DATA) if row["churn"] in {"Yes", "No"}
            and all(row[field] is not None for field in required)]
    discount_offer(rows)
    senior_offer(rows)


if __name__ == "__main__":
    main()
