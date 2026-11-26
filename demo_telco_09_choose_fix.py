"""Screen retention offers using observational customer records."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "SeniorCitizen": {1: "senior citizens", 0: "non-seniors"},
    "gender": {"Female": "women", "Male": "men"},
    "partner": {"Yes": "customers with a partner", "No": "customers without a partner"},
    "dependents": {
        "Yes": "customers with dependents",
        "No": "customers without dependents",
    },
}


def load_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for record in csv.DictReader(source):
            customer = {}
            for name, value in record.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                key = name.rstrip("+-")
                if value in ("", "?"):
                    customer[key] = None
                elif name[0].isupper():
                    customer[key] = float(value)
                else:
                    customer[key] = value
            if customer["churn"] in ("Yes", "No"):
                yield customer


def churn_count(customers):
    return sum(customer["churn"] == "Yes" for customer in customers)


def recommend_discount(customers):
    candidates = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [
                row for row in customers
                if row[field] == value and row["MonthlyCharges"] is not None
            ]
            cost = DISCOUNT * sum(row["MonthlyCharges"] for row in group)
            if cost > 0:
                lost = churn_count(group)
                candidates.append((lost / cost, label, len(group), lost, cost))

    _, label, size, lost, cost = max(candidates)
    print(f"10% monthly discount — start with {label}.")
    print(f"  {lost:,} of {size:,} customers in this group churned ({lost / size:.1%}).")
    print(f"  Giving the entire group the offer would cost ${cost:,.0f} per month")
    print("  at the recorded prices and group size.")
    print("  This group has the most observed churn per dollar of discount")
    print("  among the eight groups compared. That ranking assumes the discount")
    print("  prevents the same share of churn in each group. The data contain")
    print("  no discount trial to measure how many customers it would retain.")


def senior_line_comparison(customers):
    seniors = [
        row for row in customers
        if row["SeniorCitizen"] == 1 and row["phoneService"] == "Yes"
        and row["multipleLines"] in ("Yes", "No")
    ]
    strata = defaultdict(lambda: {"Yes": [], "No": []})
    for row in seniors:
        tenure = row["tenure"]
        if None in (tenure, row["contract"], row["internetService"]):
            continue
        # Tenure is symbolic in the source header, though its values are months.
        tenure_band = float(tenure) // 12
        key = (row["contract"], row["internetService"], tenure_band)
        strata[key][row["multipleLines"]].append(row)

    eligible = sum(row["multipleLines"] == "No" for row in seniors)
    matched = baseline_churn = 0
    expected_churn = 0.0
    for groups in strata.values():
        single, multiple = groups["No"], groups["Yes"]
        if single and multiple:
            matched += len(single)
            baseline_churn += churn_count(single)
            expected_churn += len(single) * churn_count(multiple) / len(multiple)

    print("\nFree additional phone line for seniors with one line")
    if not matched:
        print("  There are too few comparable records to estimate a churn difference.")
        return

    baseline = baseline_churn / matched
    comparison = expected_churn / matched
    difference = comparison - baseline
    direction = "lower" if difference < 0 else "higher"
    print(f"  Among {matched:,} of {eligible:,} eligible seniors with comparable records,")
    print(f"  {baseline:.1%} churned. The rate for seniors with multiple lines, adjusted")
    print(f"  to the same mix of contracts, internet services, and tenure bands,")
    print(f"  was {comparison:.1%}, or {abs(difference) * 100:.1f} percentage points {direction}.")
    print("  The records show who had multiple lines. They do not show who")
    print("  received a free line, so the churn improvement from the offer is")
    print("  unknown. A randomized pilot would measure it directly.")


def main():
    customers = list(load_customers())
    recommend_discount(customers)
    senior_line_comparison(customers)


if __name__ == "__main__":
    main()
