"""Summarize observed telco churn and the services retained customers use."""

from collections import Counter
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import load_customers


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
GROUPS = {
    "contract": "Contract",
    "internetService": "Internet",
    "paymentMethod": "Payment",
    "techSupport": "Tech support",
    "onlineSecurity": "Online security",
}
SERVICES = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def tenure_group(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def display(value):
    return value.replace("_", " ")


def print_churn(customers):
    totals, departures = Counter(), Counter()
    for row in customers:
        groups = [(label, row[field]) for field, label in GROUPS.items()]
        if row["tenure"] is not None:
            groups.append(("Tenure", tenure_group(int(row["tenure"]))))
        for label, value in groups:
            if value is not None:
                group = label, display(value)
                totals[group] += 1
                departures[group] += row["churn"] == "Yes"

    left = sum(row["churn"] == "Yes" for row in customers)
    print("Which groups have the highest churn rates?")
    print(f"In this snapshot, {left:,} of {len(customers):,} customers left "
          f"({left / len(customers):.1%}).")
    print("Top five groups across contract, tenure, internet, payment, support, "
          "and security. Groups can overlap.")
    for group in sorted(totals, key=lambda g: departures[g] / totals[g], reverse=True)[:5]:
        label, value = group
        print(f"  {label} — {value}: {departures[group] / totals[group]:.1%} "
              f"({departures[group]:,} of {totals[group]:,} left)")


def print_loyal_profile(customers):
    retained = [row for row in customers if row["churn"] == "No"]
    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means still a customer in this snapshot ({len(retained):,} people).")
    for field, label in (("contract", "Most common contract"),
                         ("internetService", "Most common internet service")):
        counts = Counter(row[field] for row in retained if row[field] is not None)
        if counts:
            value, count = counts.most_common(1)[0]
            print(f"  {label}: {display(value)} ({count / counts.total():.1%}).")

    months = [int(row["tenure"]) for row in retained if row["tenure"] is not None]
    if months:
        print(f"  Median tenure: {median(months):g} months.")
    print("  Share of retained customers with each service:")
    for field, label in SERVICES.items():
        known = [row[field] for row in retained if row[field] is not None]
        if known:
            print(f"    {label}: {known.count('Yes') / len(known):.1%}")


if __name__ == "__main__":
    customers = [row for _, row in load_customers(DATA) if row["churn"] in ("Yes", "No")]
    print_churn(customers)
    print_loyal_profile(customers)
