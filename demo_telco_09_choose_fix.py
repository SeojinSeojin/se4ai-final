"""Use historical churn to prioritize two telecom retention offers."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "gender": {"Female": "women", "Male": "men"},
    "SeniorCitizen": {1: "senior citizens", 0: "non-seniors"},
    "partner": {"Yes": "customers with a partner", "No": "customers without a partner"},
    "dependents": {
        "Yes": "customers with dependents",
        "No": "customers without dependents",
    },
}


def load_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        customers = []
        for raw in csv.DictReader(source):
            if raw["churn"].strip() not in {"Yes", "No"}:
                continue
            customer = {}
            for name, raw_value in raw.items():
                if name == "customerID" or name.endswith("X"):
                    continue
                value = raw_value.strip()
                customer[name] = (
                    None if value in {"", "?"}
                    else float(value) if name[0].isupper()
                    else value
                )
            customers.append(customer)
    return customers


def recommend_discount(customers):
    # Groups overlap because only one of these offers will be selected.
    options = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [
                row for row in customers
                if row[field] == value and row["MonthlyCharges-"] is not None
            ]
            cost = DISCOUNT * sum(row["MonthlyCharges-"] for row in group)
            if cost > 0:
                churners = sum(row["churn"] == "Yes" for row in group)
                options.append((churners / cost, label, len(group), churners, cost))

    efficiency, label, size, churners, cost = max(options)
    print(f"10% monthly discount: target {label}.")
    print(
        f"In the data, {churners:,} of {size:,} customers in this group left "
        f"({churners / size:.1%}). Offering the discount to the whole group "
        f"would cost about ${cost:,.0f} per month at their recorded bills."
    )
    print(
        f"This group reaches {efficiency * 1000:.1f} historical churners per "
        "$1,000 of monthly discounts, the most across the gender, senior status, "
        "partner status, and dependent status groups. This prioritizes retention "
        "per dollar if the discount prevents the same share of churn in each "
        "group. The data do not measure how many customers the discount would save."
    )


def senior_line_comparison(customers):
    seniors = [row for row in customers if row["SeniorCitizen"] == 1]
    # Compare customers on the same contract and internet service, with
    # tenure in the same band (0–11, 12–23, 24–47, or 48+ months).
    strata = defaultdict(lambda: {"No": [0, 0], "Yes": [0, 0]})
    eligible = 0
    for row in seniors:
        lines = row["multipleLines"]
        if row["phoneService"] != "Yes" or lines not in {"No", "Yes"}:
            continue
        eligible += lines == "No"
        contract, internet = row["contract"], row["internetService"]
        if None in (row["tenure"], contract, internet):
            continue
        tenure = int(row["tenure"])
        band = sum(tenure >= cutoff for cutoff in (12, 24, 48))
        counts = strata[contract, internet, band][lines]
        counts[0] += 1
        counts[1] += row["churn"] == "Yes"

    matched = single_churn = 0
    expected_multi_churn = 0.0
    for counts in strata.values():
        single_count, single_left = counts["No"]
        multi_count, multi_left = counts["Yes"]
        if single_count and multi_count:
            matched += single_count
            single_churn += single_left
            expected_multi_churn += single_count * multi_left / multi_count

    print("\nFree additional phone line for senior citizens:")
    if not matched:
        print("The data have no comparable single-line and multi-line seniors.")
        return
    single_rate = single_churn / matched
    multi_rate = expected_multi_churn / matched
    gap = multi_rate - single_rate
    overall_rate = sum(row["churn"] == "Yes" for row in seniors) / len(seniors)
    # Illustrative scenario where the observed difference applies to matched
    # single-line seniors and all other seniors keep their observed churn.
    projected_rate = overall_rate + gap * matched / len(seniors)
    print(
        f"Among {matched:,} of {eligible:,} seniors with one phone line who had "
        f"a comparison group, churn was {single_rate:.1%}. After accounting "
        f"for contract, internet service, and time as a customer, churn among "
        f"multi-line seniors was {multi_rate:.1%}."
    )
    print(
        f"That is {abs(gap) * 100:.1f} percentage points "
        f"{'higher' if gap >= 0 else 'lower'} for multi-line seniors. "
        f"If the offer produced that same difference for those {matched:,} seniors "
        f"and churn stayed the same for everyone else, overall senior churn "
        f"would move from {overall_rate:.1%} to {projected_rate:.1%}."
    )
    print(
        "This is a scenario based on customers' existing phone plans. "
        "The effect of offering a free line, including how many seniors would "
        "accept it, is unknown."
    )


def main():
    customers = load_customers()
    recommend_discount(customers)
    senior_line_comparison(customers)


if __name__ == "__main__":
    main()
