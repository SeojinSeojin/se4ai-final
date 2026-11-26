"""Report recorded churn rates and describe customers who stayed."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import number


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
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
    "tenure": "Tenure",
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    "contract": "Contract",
    "paperlessBilling": "Paperless billing",
    "paymentMethod": "Payment method",
    **SERVICES,
}
MISSING = {"", "?"}


def label(value):
    return value.replace("_", " ")


def churn_report(customers):
    churned = sum(row["churn"] == "Yes" for row in customers)
    print("Which groups have the highest churn rates?")
    print(f"In this data snapshot, {churned:,} of {len(customers):,} customers "
          f"churned ({churned / len(customers):.1%}).")
    print("Highest rates by customer characteristic. Groups can overlap.")
    ranked = []
    for column, name in GROUPS.items():
        totals, losses = Counter(), Counter()
        for row in customers:
            value = row[column]
            if value in MISSING:
                continue
            if column == "tenure":
                months = number(row, column)
                value = "0–12 months" if months <= 12 else (
                    "13–24 months" if months <= 24 else "25+ months"
                )
            elif column == "SeniorCitizen":
                value = {"0": "No", "1": "Yes"}[value]
            totals[value] += 1
            losses[value] += row["churn"] == "Yes"
        ranked.extend(
            (losses[value] / total, losses[value], total, name, value)
            for value, total in totals.items()
        )
    for rate, lost, total, name, value in sorted(ranked, reverse=True)[:8]:
        print(f"- {name} ({label(value)}) — {rate:.1%} churned ({lost:,} of {total:,})")


def loyal_profile(customers):
    stayed = [row for row in customers if row["churn"] == "No"]
    months = [number(row, "tenure") for row in stayed]
    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means the customer stayed in this snapshot ({len(stayed):,} customers).")
    print(f"- Tenure — median of {median(m for m in months if m is not None):g} months.")
    for column in ("contract", "phoneService", "internetService"):
        counts = Counter(row[column] for row in stayed if row[column] not in MISSING)
        if column == "internetService" and "No" in counts:
            counts["No internet service"] = counts.pop("No")
        total = sum(counts.values())
        summary = ", ".join(f"{label(value)} {count / total:.1%}"
                            for value, count in counts.most_common())
        print(f"- {GROUPS[column]} — {summary}.")
    print("Service uptake among customers who stayed and have the relevant phone or internet service")
    for column in SERVICES:
        if column in ("phoneService", "internetService"):
            continue
        known = Counter(row[column] for row in stayed)
        total = known["Yes"] + known["No"]
        if total:
            print(f"- {SERVICES[column]} — {known['Yes'] / total:.1%} subscribe.")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [row for row in csv.DictReader(source) if row["churn"] in {"Yes", "No"}]
    churn_report(customers)
    loyal_profile(customers)


if __name__ == "__main__":
    main()
