"""Summarize two retention offers using the historical telco records."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
# A planning scenario for ranking offers, not an effect measured in the CSV.
RELATIVE_CHURN_REDUCTION = 0.10
DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"No": "Customers without a partner", "Yes": "Customers with a partner"},
    "dependents": {"No": "Customers without dependents", "Yes": "Customers with dependents"},
}


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            customer = {}
            for header, raw in row.items():
                if header.endswith("X"):
                    continue
                name = header.rstrip("+-")
                value = raw.strip()
                if value in {"?", ""}:
                    customer[name] = None
                elif name[0].isupper():
                    customer[name] = float(value)
                else:
                    customer[name] = value
            if customer["churn"] in {"Yes", "No"}:
                yield customer


def recommend_discount(customers):
    groups = defaultdict(list)
    for customer in customers:
        bill = customer["MonthlyCharges"]
        if bill is None or bill <= 0:
            continue
        for field, labels in DEMOGRAPHICS.items():
            label = labels.get(customer[field])
            if label is not None:
                groups[label].append(customer)

    def offer(group):
        cost = DISCOUNT * sum(customer["MonthlyCharges"] for customer in group)
        churners = sum(customer["churn"] == "Yes" for customer in group)
        return cost, churners

    def churners_per_dollar(label):
        cost, churners = offer(groups[label])
        return churners / cost

    label = max(groups, key=churners_per_dollar)
    group = groups[label]
    cost, churners = offer(group)
    print("10% monthly discount")
    print(f"Start with {label.lower()}. In the records, {churners:,} of "
          f"{len(group):,} customers in this group left ({churners / len(group):.1%}).")
    print(f"Covering everyone in this group would cost ${cost:,.0f} per month "
          "at their recorded bills.")
    print("This group had the most recorded departures "
          "per discount dollar among the age, gender, partner and dependent groups checked.")
    print(f"If the offer prevented {RELATIVE_CHURN_REDUCTION:.0%} of departures "
          f"in each group, this choice would retain about "
          f"{churners * RELATIVE_CHURN_REDUCTION:,.0f} customers over the period "
          "represented by the churn data.")
    print("That assumes the same fraction of departures is preventable in every "
          "group. The records contain no discount trial to measure that fraction.")


def estimate_senior_line_offer(customers):
    # Compare seniors with similar contracts, internet plans, and tenure.
    strata = defaultdict(lambda: {"No": [0, 0], "Yes": [0, 0]})
    eligible = 0
    for customer in customers:
        lines = customer["multipleLines"]
        if customer["SeniorCitizen"] != 1 or customer["phoneService"] != "Yes":
            continue
        eligible += lines == "No"
        contract = customer["contract"]
        internet = customer["internetService"]
        tenure = customer["tenure"]
        if lines not in {"Yes", "No"} or None in (contract, internet, tenure):
            continue
        # The CSV stores tenure in months under a lowercase header.
        key = contract, internet, int(tenure) // 12
        counts = strata[key][lines]
        counts[0] += 1
        counts[1] += customer["churn"] == "Yes"

    matched = observed = 0
    expected = 0.0
    for counts in strata.values():
        single_count, single_churn = counts["No"]
        multi_count, multi_churn = counts["Yes"]
        if single_count and multi_count:
            matched += single_count
            observed += single_churn
            expected += single_count * multi_churn / multi_count

    print("\nFree additional phone line for seniors")
    if not matched:
        print("The records have too few comparable seniors to estimate a difference.")
        return
    current_rate = observed / matched
    comparison_rate = expected / matched
    change = 100 * (comparison_rate - current_rate)
    print(f"Among {matched:,} of {eligible:,} senior customers with one phone line "
          f"who had comparable customers with multiple lines, {current_rate:.1%} left.")
    print(f"The comparable multiple-line churn rate was {comparison_rate:.1%}, "
          "after accounting for contract, internet service and years as a customer.")
    print(f"That is {abs(change):.1f} percentage points "
          f"{'higher' if change >= 0 else 'lower'} for seniors with multiple lines.")
    print("The records show who already had multiple lines. A randomized offer "
          "to seniors with one line would measure how much a free line changes churn.")


def main():
    customers = list(read_customers())
    recommend_discount(customers)
    estimate_senior_line_offer(customers)


if __name__ == "__main__":
    main()
