"""Compare two retention offers using the historical Telco churn data."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "SeniorCitizen": {"1": "senior citizens", "0": "non-seniors"},
    "gender": {"Female": "women", "Male": "men"},
    "partner": {"Yes": "customers with a partner", "No": "customers without a partner"},
    "dependents": {
        "Yes": "customers with dependents",
        "No": "customers without dependents",
    },
}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            for name, value in row.items():
                value = value.strip()
                if not value or value == "?" or name.endswith("X"):
                    row[name] = None
                elif name[0].isupper():
                    row[name] = float(value)
                else:
                    row[name] = value
            if row["churn"] in {"Yes", "No"}:
                yield row


def churn_count(customers):
    return sum(row["churn"] == "Yes" for row in customers)


def recommend_discount(customers):
    groups = defaultdict(list)
    for row in customers:
        if row["MonthlyCharges-"] is None:
            continue
        for field, labels in DEMOGRAPHICS.items():
            # The senior flag is numeric under the MOOT header convention.
            value = row[field]
            if field == "SeniorCitizen" and value is not None:
                value = str(int(value))
            if value in labels:
                groups[labels[value]].append(row)

    results = []
    for label, members in groups.items():
        cost = DISCOUNT * sum(row["MonthlyCharges-"] for row in members)
        churned = churn_count(members)
        if cost > 0:
            results.append((1000 * churned / cost, label, len(members), churned, cost))
    results.sort(reverse=True)
    score, label, size, churned, cost = results[0]
    print(f"1. Offer the 10% monthly discount to {label}.")
    print(f"   In this dataset, {churned:,} of {size:,} customers in that group "
          f"left ({churned / size:.1%}).")
    print(f"   Discounting every bill in the group would cost about ${cost:,.0f} per month.")
    print(f"   The group had {score:.1f} historical churners per $1,000 in monthly "
          "discount cost, the highest among the age, gender, partner and dependent groups.")
    runner_score, runner_label, *_ = results[1]
    print(f"   The next group, {runner_label}, had {runner_score:.1f} per $1,000.")
    print("   This ranking assumes the discount prevents the same fraction of churn "
          "in each group. The data contain no discount trial to measure that fraction.")


def estimate_senior_line_offer(customers):
    # Compare customers in the same contract, internet plan, and tenure band.
    strata = defaultdict(lambda: {"No": [], "Yes": []})
    eligible = 0
    for row in customers:
        if (row["SeniorCitizen"] != 1 or row["phoneService"] != "Yes"
                or row["multipleLines"] not in {"No", "Yes"}):
            continue
        eligible += row["multipleLines"] == "No"
        if any(row[field] is None for field in ("tenure", "contract", "internetService")):
            continue
        tenure = int(row["tenure"])
        tenure_band = sum(tenure > cutoff for cutoff in (6, 12, 24, 48))
        key = (row["contract"], row["internetService"], tenure_band)
        strata[key][row["multipleLines"]].append(row)

    covered = observed_churn = 0
    expected_churn = 0.0
    for stratum in strata.values():
        single, multiple = stratum["No"], stratum["Yes"]
        if not single or not multiple:
            continue
        covered += len(single)
        observed_churn += churn_count(single)
        # Weight the existing multi-line rate by the number who could get the offer.
        expected_churn += len(single) * churn_count(multiple) / len(multiple)

    print("\n2. A free second line for seniors who already have one phone line.")
    if not covered:
        print("   There were no comparable seniors with multiple lines in the data.")
        return
    current, comparison = observed_churn / covered, expected_churn / covered
    change = comparison - current
    print(f"   Churn was {current:.1%} for single-line seniors in the comparison. "
          f"The adjusted rate for seniors with multiple lines was {comparison:.1%}.")
    direction = "higher" if change > 0 else "lower"
    print(f"   That is {abs(change) * 100:.1f} percentage points {direction}, after "
          "accounting for contract, internet service and time as a customer.")
    print(f"   The comparison covers {covered:,} of {eligible:,} single-line seniors.")
    print("   The data show which customers already had multiple lines. A trial "
          "would be needed to measure how churn responds to offering a line for free.")


def main():
    customers = list(load_customers())
    recommend_discount(customers)
    estimate_senior_line_offer(customers)


if __name__ == "__main__":
    main()
