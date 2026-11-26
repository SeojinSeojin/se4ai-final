"""Compare two retention offers using the historical telco customer data."""

import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
ASSUMED_RELATIVE_CHURN_REDUCTION = 0.10
MIN_PER_LINE_GROUP = 5

DEMOGRAPHICS = {
    "SeniorCitizen": {"0": "non-seniors", "1": "seniors"},
    "gender": {"Female": "women", "Male": "men"},
    "partner": {"No": "without a partner", "Yes": "with a partner"},
    "dependents": {"No": "without dependents", "Yes": "with dependents"},
}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def discount_results(customers):
    groups = defaultdict(list)
    for customer in customers:
        charge = customer["MonthlyCharges-"]
        if charge.strip() in {"", "?"} or customer["churn"] not in {"Yes", "No"}:
            continue
        demographics = tuple(
            labels.get(customer[column]) for column, labels in DEMOGRAPHICS.items()
        )
        for segment in product(*[(None, value) if value else (None,) for value in demographics]):
            if any(segment):
                groups[segment].append((float(charge), customer["churn"] == "Yes"))

    results = []
    for segment, members in groups.items():
        cost = DISCOUNT * sum(charge for charge, _ in members)
        if cost <= 0:
            continue
        churned = sum(churn for _, churn in members)
        saved = ASSUMED_RELATIVE_CHURN_REDUCTION * churned
        label = ", ".join(value for value in segment if value)
        results.append((saved / cost, label, len(members), churned, cost, saved))
    return max(results) if results else None


def line_results(customers):
    # Compare seniors with the same contract, internet type and broad tenure band.
    strata = defaultdict(lambda: defaultdict(list))
    eligible = 0
    for customer in customers:
        if customer["SeniorCitizen"] != "1" or customer["phoneService"] != "Yes":
            continue
        lines = customer["multipleLines"]
        if lines not in {"Yes", "No"}:
            continue
        eligible += lines == "No"
        tenure = customer["tenure"]
        contract = customer["contract"]
        internet = customer["internetService"]
        if any(value.strip() in {"", "?"} for value in (tenure, contract, internet)):
            continue
        if customer["churn"] not in {"Yes", "No"}:
            continue
        months = float(tenure)
        band = sum(months > boundary for boundary in (12, 36))
        strata[contract, internet, band][lines].append(customer["churn"] == "Yes")

    matched = baseline_churn = expected_churn = 0
    for groups in strata.values():
        single, multiple = groups["No"], groups["Yes"]
        if min(len(single), len(multiple)) < MIN_PER_LINE_GROUP:
            continue
        matched += len(single)
        baseline_churn += sum(single)
        expected_churn += len(single) * sum(multiple) / len(multiple)
    if matched:
        return eligible, matched, baseline_churn / matched, expected_churn / matched
    return None


def main():
    customers = load_customers()

    print("1. Where to offer the 10% monthly discount")
    discount = discount_results(customers)
    if discount:
        efficiency, label, count, churned, cost, saved = discount
        print(f"Start with {label} ({count:,} customers).")
        print(
            f"Their recorded churn rate was {churned / count:.1%}. Discounting every "
            f"bill in this group would cost about ${cost:,.0f} per month."
        )
        print(
            f"If the offer prevents {ASSUMED_RELATIVE_CHURN_REDUCTION:.0%} of the "
            f"departures that would otherwise occur in every group, this group "
            f"would retain about {saved:.1f} customers over the same period as the "
            f"churn data. That is {1_000 * efficiency:.1f} per $1,000 of monthly "
            "discount cost, the highest among the demographic groups compared."
        )
        print(
            "The data contain no discount trial, so the assumed response is a "
            "planning scenario. The ranking favors retention per dollar."
        )
    else:
        print("There are no usable billing and churn records for ranking demographics.")

    print("\n2. What a free additional phone line might do for seniors")
    line = line_results(customers)
    if line:
        eligible, matched, baseline, comparison = line
        change = 100 * (comparison - baseline)
        direction = "higher" if change > 0 else "lower"
        print(
            f"Among comparable seniors, the estimated churn rate goes from "
            f"{baseline:.1%} with one line to {comparison:.1%} with multiple lines "
            f"({abs(change):.1f} percentage points {direction})."
        )
        print(
            f"The comparison covers {matched:,} of {eligible:,} seniors with one "
            "line. It uses seniors with similar tenure, the same contract type "
            "and the same internet service type."
        )
        print(
            "This is a historical comparison. A trial of the free offer would "
            "measure its effect, including how many seniors accept it."
        )
    else:
        print("There are too few comparable seniors to estimate a churn difference.")


if __name__ == "__main__":
    main()
