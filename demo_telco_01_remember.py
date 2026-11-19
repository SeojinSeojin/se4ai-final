"""Describe observed churn and the customers who stayed."""

from collections import defaultdict
from statistics import median

import ezr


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


def tenure_band(months):
    if months == "?":
        return months
    if months <= 12:
        return "First year (0–12 months)"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def highest_churn(customers, column, group_by):
    groups = defaultdict(list)
    for row in customers:
        group = group_by(row[column])
        if group != "?":
            groups[group].append(row["churn"])
    rates = [(outcomes.count("Yes") / len(outcomes), len(outcomes), group,
              outcomes.count("Yes")) for group, outcomes in groups.items()]
    rate, total, group, left = max(rates)
    return f"{group.replace('_', ' ')} — {rate:.1%} ({left:,} of {total:,} customers)"


def main():
    source = ezr.csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    header = next(source)
    customers = [dict(zip(header, row)) for row in source]
    customers = [row for row in customers if row["churn"] in ("Yes", "No")]
    stayed = [row for row in customers if row["churn"] == "No"]
    left = len(customers) - len(stayed)

    print("1. Which groups have the highest churn rates?")
    print(f"In this dataset, {left:,} of {len(customers):,} customers left "
          f"({left / len(customers):.1%}).")
    print("Highest rate within each category (groups can overlap):")
    for label, column in [
        ("Contract", "contract"), ("Tenure", "tenure"),
        ("Internet service", "internetService"), ("Payment method", "paymentMethod"),
    ]:
        group_by = tenure_band if column == "tenure" else str
        print(f"  {label}: {highest_churn(customers, column, group_by)}")

    print("\n2. What does a typical loyal customer look like?")
    print(f"Here, loyal means one of the {len(stayed):,} customers recorded as staying.")
    months = median(row["tenure"] for row in stayed if row["tenure"] != "?")
    print(f"  Median time as a customer: {months:g} months")
    print("  Most common contract and service choices among customers who stayed:")
    for column, label in {"contract": "Contract", **SERVICES}.items():
        summary = ezr.adds((row[column] for row in stayed), ezr.Sym())
        choice = ezr.mid(summary)
        if summary.n:
            print(f"    {label}: {choice.replace('_', ' ')} "
                  f"({summary.has[choice] / summary.n:.1%})")


if __name__ == "__main__":
    main()
