"""Summarize observed customer churn and the profile of customers who stayed."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100

SERVICES = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}
GROUPS = {
    "contract": "Contract",
    "tenure": "Tenure",
    "SeniorCitizen": "Senior citizen",
    "gender": "Gender",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    "paperlessBilling": "Paperless billing",
    "paymentMethod": "Payment method",
    **SERVICES,
}


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            customer = {}
            for header, raw in row.items():
                if header.endswith("X"):
                    continue
                name = header.rstrip("+-")
                value = raw.strip()
                if value in ("", "?"):
                    customer[name] = None
                elif name[0].isupper():
                    customer[name] = float(value)
                else:
                    customer[name] = value
            if customer["churn"] in ("Yes", "No"):
                yield customer


def tenure_group(value):
    months = int(value)
    if months <= 6:
        return "0–6 months"
    if months <= 12:
        return "7–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def display(value):
    return str(value).replace("_(automatic)", " (automatic)").replace("_", " ")


def churn_groups(customers):
    totals = Counter()
    churned = Counter()
    for customer in customers:
        for field, label in GROUPS.items():
            value = customer[field]
            if value is None:
                continue
            if field == "tenure":
                value = tenure_group(value)
            elif field == "SeniorCitizen":
                value = "Yes" if value == 1 else "No"
            group = (label, display(value))
            totals[group] += 1
            churned[group] += customer["churn"] == "Yes"

    eligible = (group for group in totals if totals[group] >= MIN_GROUP_SIZE)
    ranked = sorted(
        eligible,
        key=lambda group: (-churned[group] / totals[group], -totals[group], group),
    )
    for label, value in ranked[:10]:
        group = (label, value)
        total, lost = totals[group], churned[group]
        print(f"  {label} — {value}: {lost / total:.1%} ({lost:,} of {total:,} churned)")


def show_loyal_profile(stayed):
    contracts = Counter(customer["contract"] for customer in stayed if customer["contract"] is not None)
    contract, count = contracts.most_common(1)[0]
    tenure = [int(customer["tenure"]) for customer in stayed if customer["tenure"] is not None]
    print(f"  Most common contract: {display(contract)} ({count / sum(contracts.values()):.1%}).")
    print(f"  Median tenure: {median(tenure):g} months.")
    print("  Services among customers who stayed (share with each service):")
    for field, label in SERVICES.items():
        values = Counter(customer[field] for customer in stayed if customer[field] is not None)
        if field == "internetService":
            for value, count in values.most_common():
                print(f"    {display(value) if value != 'No' else 'No internet service'}: "
                      f"{count / sum(values.values()):.1%}")
        else:
            print(f"    {label}: {values['Yes'] / sum(values.values()):.1%}")


def main():
    customers = list(read_customers())
    by_churn = defaultdict(list)
    for customer in customers:
        by_churn[customer["churn"]].append(customer)

    lost = len(by_churn["Yes"])
    print("1. Which groups had the highest churn in this data?")
    print(f"  Overall, {lost:,} of {len(customers):,} customers churned ({lost / len(customers):.1%}).")
    print(f"  Highest observed rates among groups with at least {MIN_GROUP_SIZE} customers.")
    print("  Groups overlap, so the counts cannot be added together.")
    churn_groups(customers)

    print("\n2. What does a typical customer who stayed look like?")
    stayed = by_churn["No"]
    print(f"  Based on {len(stayed):,} customers recorded as having stayed.")
    show_loyal_profile(stayed)


if __name__ == "__main__":
    main()
