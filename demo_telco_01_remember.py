"""Summarize observed churn and the customer profile among those who stayed."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 50
ADD_ONS = {
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}
GROUP_FIELDS = {
    "contract": "Contract",
    "tenure": "Tenure",
    "internetService": "Internet service",
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    **ADD_ONS,
    "paperlessBilling": "Paperless billing",
    "paymentMethod": "Payment method",
    "SeniorCitizen": "Senior citizen",
    "gender": "Gender",
    "partner": "Has a partner",
    "dependents": "Has dependents",
}


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        headers = [
            (index, name.rstrip("+-"), name[0].isupper())
            for index, name in enumerate(next(reader))
            if not name.endswith("X")
        ]
        for cells in reader:
            if not cells:
                continue
            customer = {}
            for index, name, numeric in headers:
                value = cells[index].strip()
                if value and value != "?":
                    customer[name] = float(value) if numeric else value
            if customer.get("churn") in {"Yes", "No"}:
                yield customer


def tenure_band(months):
    # Tenure is stored as a symbol in this CSV, but represents months.
    months = int(months)
    if months <= 6:
        return "0–6 months"
    if months <= 12:
        return "7–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def display_value(field, value):
    if field == "SeniorCitizen":
        return "Yes" if value == 1 else "No"
    if field == "internetService" and value == "No":
        return "No internet service"
    return value.replace("_", " ")


def print_churn_groups(customers):
    churned = sum(customer["churn"] == "Yes" for customer in customers)
    print("Which groups have the highest churn rates?")
    print(f"Overall, {churned:,} of {len(customers):,} customers left "
          f"({churned / len(customers):.1%}) in this data snapshot.")
    print("Highest rates among groups of at least "
          f"{MIN_GROUP_SIZE} customers, comparing one characteristic at a time.")
    print("Customers can appear in more than one group.")
    ranked = []
    for field, label in GROUP_FIELDS.items():
        totals = Counter()
        departures = Counter()
        for customer in customers:
            if field not in customer:
                continue
            value = customer[field]
            group = tenure_band(value) if field == "tenure" else display_value(field, value)
            totals[group] += 1
            departures[group] += customer["churn"] == "Yes"
        ranked.extend(
            (departures[group] / total, departures[group], total, label, group)
            for group, total in totals.items()
            if total >= MIN_GROUP_SIZE
        )
    for rate, left, total, label, group in sorted(ranked, reverse=True)[:8]:
        print(f"  {label} — {group}: {rate:.1%} ({left:,} of {total:,} left)")


def print_common_value(customers, field, label):
    counts = Counter(customer[field] for customer in customers if field in customer)
    if counts:
        value, count = counts.most_common(1)[0]
        print(f"  {label}: {display_value(field, value)} "
              f"({count / sum(counts.values()):.1%}).")


def print_loyal_profile(customers):
    stayed = [customer for customer in customers if customer["churn"] == "No"]
    months = [int(customer["tenure"]) for customer in stayed if "tenure" in customer]
    print("\nWhat does a typical loyal customer look like?")
    print(f"Among the {len(stayed):,} customers who stayed, these are the most "
          "common choices for each feature and the median tenure.")
    print_common_value(stayed, "contract", "Contract")
    print(f"  Tenure: {median(months):g} months (median).")
    print_common_value(stayed, "phoneService", "Has phone service")
    print_common_value(stayed, "internetService", "Internet service")
    phone_customers = [customer for customer in stayed if customer.get("phoneService") == "Yes"]
    print_common_value(phone_customers, "multipleLines", "Multiple lines among phone customers")
    internet_customers = [
        customer for customer in stayed if customer.get("internetService") in {"DSL", "Fiber_optic"}
    ]
    print("  Among customers who stayed and had internet, the share using each add-on was:")
    for field, label in ADD_ONS.items():
        counts = Counter(customer.get(field) for customer in internet_customers)
        known = counts["Yes"] + counts["No"]
        if known:
            print(f"    {label}: {counts['Yes'] / known:.1%}.")


def main():
    customers = list(read_customers())
    print_churn_groups(customers)
    print_loyal_profile(customers)


if __name__ == "__main__":
    main()
