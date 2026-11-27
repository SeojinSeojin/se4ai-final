"""Summarize observed churn and retained customers for John."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import read_moot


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
    "contract": "Contract",
    "tenure": "Time as a customer",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    **SERVICES,
}


def tenure_group(months):
    if months <= 12:
        return "First 12 months"
    if months <= 24:
        return "13–24 months"
    return "More than 24 months"


def show_churn(customers):
    churned = sum(row["churn"] == "Yes" for row in customers)
    print("Which groups have the highest churn rates?")
    print(f"In this snapshot, {churned:,} of {len(customers):,} customers left "
          f"({churned / len(customers):.1%}).")
    print("Highest rates by contract, tenure, billing, or service. Groups can overlap.")
    rates = []
    for field, label in GROUPS.items():
        groups = defaultdict(list)
        for row in customers:
            value = row[field]
            if value is not None:
                group = tenure_group(int(value)) if field == "tenure" else value
                groups[group].append(row["churn"] == "Yes")
        for group, outcomes in groups.items():
            left = sum(outcomes)
            rates.append((left / len(outcomes), len(outcomes), left, label, group))
    for rate, size, left, label, group in sorted(rates, reverse=True)[:8]:
        print(f"  {label} | {group.replace('_', ' ')} | {rate:.1%} ({left:,} of {size:,} left)")


def show_loyal(customers):
    retained = [row for row in customers if row["churn"] == "No"]
    months = median(int(row["tenure"]) for row in retained if row["tenure"] is not None)
    print("\nWhat does a typical loyal customer look like?")
    print(f"Among the {len(retained):,} customers who stayed, median tenure was {months:g} months.")
    print("Most common answers for contract and services, shown one feature at a time.")
    for field, label in {"contract": "Contract", **SERVICES}.items():
        counts = Counter(row[field] for row in retained if row[field] is not None)
        value, count = counts.most_common(1)[0]
        print(f"  {label} | {value.replace('_', ' ')} ({count / sum(counts.values()):.1%})")


def main():
    customers = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    show_churn(customers)
    show_loyal(customers)


if __name__ == "__main__":
    main()
