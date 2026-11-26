"""Summarize churn and retained customers in the telco data snapshot."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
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
    "tenure_band": "Tenure",
    **SERVICES,
    "paperlessBilling": "Paperless billing",
    "paymentMethod": "Payment method",
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "partner": "Has a partner",
    "dependents": "Has dependents",
}


def tenure_band(months):
    if months is None:
        return None
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def display(value):
    return {"0": "No", "1": "Yes"}.get(value, value.replace("_", " "))


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            customer = {
                name.rstrip("+-"): None if raw.strip() == "?" else raw.strip() or None
                for name, raw in row.items()
                if not name.endswith("X")
            }
            if customer["churn"] in ("Yes", "No"):
                # The dataset stores tenure in months despite its lowercase header.
                tenure = customer["tenure"]
                customer["tenure"] = int(tenure) if tenure is not None else None
                customer["tenure_band"] = tenure_band(customer["tenure"])
                yield customer


def print_churn_groups(customers):
    totals = Counter()
    churned = Counter()
    for customer in customers:
        for field in GROUPS:
            value = customer[field]
            if value is not None:
                group = (field, value)
                totals[group] += 1
                if customer["churn"] == "Yes":
                    churned[group] += 1

    overall = sum(customer["churn"] == "Yes" for customer in customers)
    print("Which groups have the highest churn rates?")
    print(f"Overall in this snapshot, {overall:,} of {len(customers):,} customers "
          f"left ({overall / len(customers):.1%}).")
    print("Highest rates by individual customer characteristic "
          "(a customer can appear in several groups):")
    ranked = sorted(totals, key=lambda group: (
        -churned[group] / totals[group], -totals[group], group
    ))
    for group in ranked[:8]:
        field, value = group
        left, total = churned[group], totals[group]
        print(f"  {GROUPS[field]} — {display(value)}: {left / total:.1%} "
              f"({left:,} of {total:,} left)")


def print_loyal_profile(customers):
    stayed = [customer for customer in customers if customer["churn"] == "No"]
    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means one of the {len(stayed):,} customers who stayed "
          "in this snapshot.")
    tenures = [customer["tenure"] for customer in stayed if customer["tenure"] is not None]
    if tenures:
        print(f"  Median tenure: {median(tenures):g} months.")

    print("  Contract mix:")
    contracts = Counter(customer["contract"] for customer in stayed if customer["contract"])
    total_contracts = sum(contracts.values())
    for contract, count in contracts.most_common():
        print(f"    {display(contract)}: {count / total_contracts:.1%}")

    print("  Services among customers who stayed:")
    for field, label in SERVICES.items():
        values = Counter(customer[field] for customer in stayed if customer[field])
        total = sum(values.values())
        if not total:
            continue
        if field == "internetService":
            mix = ", ".join(
                f"{'no internet service' if value == 'No' else display(value)} "
                f"{count / total:.1%}" for value, count in values.most_common()
            )
            print(f"    {label}: {mix}")
        else:
            print(f"    {label}: {values['Yes'] / total:.1%} have it")


def main():
    customers = list(read_customers())
    print_churn_groups(customers)
    print_loyal_profile(customers)


if __name__ == "__main__":
    main()
