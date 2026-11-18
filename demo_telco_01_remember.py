"""Summarize observed churn and describe customers who stayed."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
GROUPS = {
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
    "contract": "Contract",
    "paperlessBilling": "Paperless billing",
    "paymentMethod": "Payment method",
}
INTERNET_ADD_ONS = (
    "onlineSecurity", "onlineBackup", "deviceProtection",
    "techSupport", "streamingTV", "streamingMovies",
)


def display(value):
    return value.replace("_", " ").replace("Month to month", "Month-to-month")


def tenure_band(value):
    # The MOOT header is symbolic, but its values represent months.
    months = int(value)
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def churn_groups(customers):
    groups = defaultdict(Counter)
    for customer in customers:
        for field, label in GROUPS.items():
            value = customer[field]
            if value == "?":
                continue
            if field == "SeniorCitizen":
                value = {"0": "No", "1": "Yes"}[value]
            groups[label, display(value)][customer["churn"]] += 1
        if customer["tenure"] != "?":
            band = tenure_band(customer["tenure"])
            groups["Tenure", band][customer["churn"]] += 1
            if customer["contract"] != "?":
                contract = display(customer["contract"])
                groups["Contract and tenure", f"{contract}, {band}"][customer["churn"]] += 1
    return groups


def show_mix(customers, field):
    counts = Counter(row[field] for row in customers if row[field] != "?")
    total = sum(counts.values())
    if total:
        mix = ", ".join(f"{display(value)} {count / total:.1%}"
                        for value, count in counts.most_common())
        print(f"  {GROUPS[field]} — {mix}")


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        customers = [
            {name: (value or "").strip() or "?" for name, value in row.items()}
            for row in csv.DictReader(source)
        ]
    known = [row for row in customers if row["churn"] in {"Yes", "No"}]
    stayed = [row for row in known if row["churn"] == "No"]
    churned = len(known) - len(stayed)

    print("1. Which groups have the highest churn rates?")
    print(f"   In this dataset, {churned:,} of {len(known):,} customers "
          f"left ({churned / len(known):.1%}).")
    print("   Highest observed rates among groups with at least 100 customers")
    ranked = []
    for (label, value), counts in churn_groups(known).items():
        total = sum(counts.values())
        if total >= 100:
            ranked.append((counts["Yes"] / total, total, label, value, counts["Yes"]))
    for rate, total, label, value, left in sorted(ranked, reverse=True)[:8]:
        print(f"   {label} — {value}   {rate:.1%} ({left:,} of {total:,} left)")
    print("   Groups can overlap. These rates describe the dataset snapshot.")

    print("\n2. What does a typical customer who stayed look like?")
    print(f"   This profile covers the {len(stayed):,} customers recorded as staying.")
    months = [int(row["tenure"]) for row in stayed if row["tenure"] != "?"]
    print(f"   Median tenure was {median(months):g} months.")
    for field in ("contract", "phoneService", "internetService"):
        show_mix(stayed, field)
    phone_customers = [row for row in stayed if row["phoneService"] == "Yes"]
    print("   Among customers with phone service")
    show_mix(phone_customers, "multipleLines")
    internet_customers = [
        row for row in stayed if row["internetService"] not in {"No", "?"}
    ]
    print("   Among customers with internet service")
    for field in INTERNET_ADD_ONS:
        show_mix(internet_customers, field)


if __name__ == "__main__":
    main()
