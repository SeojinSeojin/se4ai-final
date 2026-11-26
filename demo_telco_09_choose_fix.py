"""Prioritize a discount pilot and compare senior churn by phone-line status."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
DEMOGRAPHICS = (
    ("SeniorCitizen", 1, "senior citizens"),
    ("SeniorCitizen", 0, "non-seniors"),
    ("dependents", "Yes", "customers with dependents"),
    ("dependents", "No", "customers without dependents"),
    ("partner", "Yes", "customers with a partner"),
    ("partner", "No", "customers without a partner"),
    ("gender", "Female", "women"),
    ("gender", "Male", "men"),
)


def load_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for raw in csv.DictReader(source):
            row = {}
            for header, value in raw.items():
                if header.endswith("X"):
                    continue
                value = value.strip()
                name = header.rstrip("+-")
                row[name] = (
                    None if value in {"", "?"}
                    else float(value) if name[0].isupper()
                    else value
                )
            if row["churn"] in {"Yes", "No"}:
                yield row


def churn_rate(customers):
    return sum(row["churn"] == "Yes" for row in customers) / len(customers)


def report_discount(customers):
    results = []
    for field, value, label in DEMOGRAPHICS:
        group = [
            row for row in customers
            if row[field] == value and row["MonthlyCharges"] is not None
        ]
        cost = DISCOUNT * sum(row["MonthlyCharges"] for row in group)
        if cost <= 0:
            continue
        at_risk = sum(row["MonthlyCharges"] for row in group if row["churn"] == "Yes")
        results.append((at_risk / cost, label, len(group), cost, churn_rate(group)))

    print("1. Who should get the 10% monthly discount?")
    if not results:
        print("There are too few records with known monthly charges to rank groups.")
        return

    results.sort(reverse=True)
    _, winner, size, cost, rate = results[0]
    print(f"Start with {winner}. In this data, {rate:.1%} of that group left.")
    print(f"Offering it to all {size:,} would cost about ${cost:,.0f} per month.")
    print("Ranking assumes the discount saves the same share of at-risk billed")
    print("revenue in each group. It uses the monthly bills of customers who left")
    print("as a proxy for revenue at risk, per dollar of discount offered.")
    for score, label, _, _, _ in results:
        print(f"  ${score:.2f} at risk per $1 of discount for {label}")
    print("The file has no discount-response data. Use a randomized pilot within")
    print("the recommended group to measure how much churn the discount prevents.")


def report_senior_lines(customers):
    single_line = []
    strata = defaultdict(lambda: {"No": [], "Yes": []})
    for row in customers:
        lines = row["multipleLines"]
        if row["SeniorCitizen"] != 1 or row["phoneService"] != "Yes" or lines not in {"No", "Yes"}:
            continue
        if lines == "No":
            single_line.append(row)
        if any(row[field] is None for field in ("tenure", "contract", "internetService")):
            continue
        # Compare customers in the same contract, internet, and tenure bands.
        # This file stores month counts in a lowercase (symbolic) column.
        tenure = int(row["tenure"])
        band = sum(tenure > cutoff for cutoff in (12, 24, 48))
        strata[row["contract"], row["internetService"], band][lines].append(row)

    print("\n2. How much might a free extra line reduce senior churn?")
    comparable = [groups for groups in strata.values() if groups["No"] and groups["Yes"]]
    matched = sum(len(groups["No"]) for groups in comparable)
    if not matched:
        print("There are too few comparable seniors to estimate a churn difference.")
        return

    # Weight both rates by the mix of seniors eligible for an additional line.
    current = sum(len(g["No"]) * churn_rate(g["No"]) for g in comparable) / matched
    with_line = sum(len(g["No"]) * churn_rate(g["Yes"]) for g in comparable) / matched
    change = (with_line - current) * 100
    print(f"Churn among all {len(single_line):,} eligible seniors was {churn_rate(single_line):.1%}.")
    print(f"For {matched:,} with comparable peers, churn was {current:.1%} with one line")
    print(f"and {with_line:.1%} among comparable seniors with multiple lines.")
    print(f"The difference was {change:+.1f} percentage points for multiple-line customers")
    print("after accounting for contract type, internet service, and time as a customer.")
    print("The file records who already had extra lines. How much a free offer")
    print("would change churn remains unknown and would need a randomized trial.")


def main():
    customers = list(load_customers())
    report_discount(customers)
    report_senior_lines(customers)


if __name__ == "__main__":
    main()
