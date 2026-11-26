"""Summarize observed churn and describe customers who stayed."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
GROUP_FIELDS = {
    "contract": "Contract",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    "phoneService": "Phone service",
    "multipleLines": "Multiple lines",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}
SERVICE_FIELDS = (
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport", "streamingTV",
    "streamingMovies",
)
MIN_GROUP_SIZE = 30


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            customer = {}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                value = raw.strip() if raw else ""
                if value in ("", "?"):
                    continue
                field = name.rstrip("+-")
                # Tenure is recorded in months despite its lowercase header.
                customer[field] = float(value) if name[0].isupper() or field == "tenure" else value
            yield customer


def tenure_band(months):
    for upper, label in ((6, "0 to 6 months"), (12, "7 to 12 months"),
                         (24, "13 to 24 months"), (48, "25 to 48 months")):
        if months <= upper:
            return label
    return "49 months or more"


def display(value):
    return str(value).replace("_", " ")


def report_churn(customers):
    groups = defaultdict(Counter)
    overall = Counter()
    for customer in customers:
        outcome = customer["churn"]
        overall[outcome] += 1
        for field, label in GROUP_FIELDS.items():
            if field in customer:
                value = customer[field]
                if field == "SeniorCitizen":
                    value = "Yes" if value == 1 else "No"
                groups[label, display(value)][outcome] += 1
        if "tenure" in customer:
            groups["Tenure", tenure_band(customer["tenure"])][outcome] += 1

    total = sum(overall.values())
    print("Which groups have the highest churn rates?")
    print(f"Overall in this dataset, {overall['Yes']:,} of {total:,} customers left "
          f"({overall['Yes'] / total:.1%}).")
    print(f"Highest rates among groups with at least {MIN_GROUP_SIZE} customers:")
    ranked = []
    for (label, value), outcomes in groups.items():
        size = sum(outcomes.values())
        if size >= MIN_GROUP_SIZE:
            left = outcomes["Yes"]
            ranked.append((left / size, left, size, label, value))
    for rate, left, size, label, value in sorted(ranked, reverse=True)[:10]:
        print(f"  {label} — {value}: {rate:.1%} ({left:,} of {size:,} left)")
    print("Customers can appear in several groups. These rates describe the dataset snapshot.")


def report_loyal(customers):
    stayed = [customer for customer in customers if customer["churn"] == "No"]
    print(f"\nWhat does a typical customer who stayed look like? ({len(stayed):,} customers)")
    months = [customer["tenure"] for customer in stayed if "tenure" in customer]
    if months:
        print(f"  Median tenure: {median(months):g} months.")
    print("  Most common contract and service choices, among customers with a recorded value:")
    for field in ("contract", *SERVICE_FIELDS):
        choices = Counter(customer[field] for customer in stayed if field in customer)
        if choices:
            value, count = choices.most_common(1)[0]
            print(f"    {GROUP_FIELDS[field]}: {display(value)} ({count / sum(choices.values()):.1%})")
    print("  Each choice is summarized separately.")


def main():
    customers = [customer for customer in load_customers()
                 if customer.get("churn") in ("Yes", "No")]
    if not customers:
        print("No customers with a recorded churn outcome were found.")
        return
    report_churn(customers)
    report_loyal(customers)


if __name__ == "__main__":
    main()
