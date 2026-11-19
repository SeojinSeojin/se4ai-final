"""Summarize observed churn and describe customers who stayed."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import read_customers


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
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


def tenure_band(value):
    if value is None:
        return None
    months = int(value)
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def readable(value):
    return value.replace("_", " ")


def print_churn(customers):
    print("1. Which groups have the highest churn rates?")
    if not customers:
        print("No known churn outcomes.")
        return

    churned = sum(row["churn"] == "Yes" for row in customers)
    print(f"Overall in this snapshot: {churned / len(customers):.1%} "
          f"({churned:,} of {len(customers):,} customers with known outcomes).")
    print("Highest-rate group in each category, ranked by churn rate. Groups can overlap.")
    categories = {
        "contract": "Contract",
        "tenure": "Tenure",
        "internetService": "Internet",
        "paymentMethod": "Payment method",
        "onlineSecurity": "Online security",
        "techSupport": "Tech support",
    }
    leaders = []
    for column, label in categories.items():
        groups = defaultdict(Counter)
        for row in customers:
            value = tenure_band(row[column]) if column == "tenure" else row[column]
            if value is not None:
                groups[value][row["churn"]] += 1
        if groups:
            rate, total, group, left = max(
                (counts["Yes"] / counts.total(), counts.total(), value, counts["Yes"])
                for value, counts in groups.items()
            )
            leaders.append((rate, total, label, group, left))

    for rate, total, label, group, left in sorted(leaders, reverse=True):
        print(f"  {label} — {readable(group)}: {rate:.1%} ({left:,} of {total:,} left)")


def print_loyal(customers):
    stayed = [row for row in customers if row["churn"] == "No"]
    print("\n2. What does a typical loyal customer look like?")
    if not stayed:
        print("No customers recorded as staying.")
        return

    print(f"Profile of the {len(stayed):,} customers recorded as staying.")
    for column, label in (("contract", "contract"), ("internetService", "internet service")):
        counts = Counter(row[column] for row in stayed if row[column] is not None)
        if counts:
            value, count = counts.most_common(1)[0]
            print(f"  Most common {label}: {readable(value)} ({count / counts.total():.1%}).")
    tenure = [int(row["tenure"]) for row in stayed if row["tenure"] is not None]
    if tenure:
        print(f"  Median time with the company: {median(tenure):g} months.")
    print("  Share who have each service, among customers with a known answer:")
    for column, label in SERVICES.items():
        counts = Counter(row[column] for row in stayed if row[column] is not None)
        if counts:
            print(f"    {label}: {counts['Yes'] / counts.total():.1%}")


def main():
    customers = [row for _, row in read_customers(DATA) if row["churn"] in ("Yes", "No")]
    print_churn(customers)
    print_loyal(customers)


if __name__ == "__main__":
    main()
