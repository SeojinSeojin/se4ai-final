"""Summarize observed customer churn and the customers who stayed."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import load_customers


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


def group_value(customer, field):
    value = customer[field]
    if field == "tenure" and value is not None:
        months = int(value)
        if months <= 12:
            return "0–12 months"
        if months <= 24:
            return "13–24 months"
        return "25+ months"
    return value


def show_churn(customers):
    churned = sum(customer["churn"] == "Yes" for customer in customers)
    print("1. Which groups have the highest churn rates?")
    print(f"Overall, {churned:,} of {len(customers):,} customers left "
          f"({churned / len(customers):.1%}) in the supplied data.")
    print("Highest rates by contract, tenure, billing, or service. Groups can overlap.")
    rates = []
    for field, label in GROUPS.items():
        groups = defaultdict(Counter)
        for customer in customers:
            value = group_value(customer, field)
            if value is not None:
                groups[value][customer["churn"]] += 1
        for value, counts in groups.items():
            size = sum(counts.values())
            rates.append((counts["Yes"] / size, label, value, counts["Yes"], size))
    for rate, label, value, left, size in sorted(rates, reverse=True)[:6]:
        print(f"  {label} — {value.replace('_', ' ')}: "
              f"{rate:.1%} ({left:,} of {size:,} left)")


def show_profile(customers):
    loyal = [customer for customer in customers if customer["churn"] == "No"]
    tenure = median(int(customer["tenure"]) for customer in loyal
                    if customer["tenure"] is not None)
    print("\n2. What does a typical loyal customer look like?")
    print(f"Among the {len(loyal):,} customers who stayed in the supplied data, "
          f"median tenure was {tenure:g} months.")
    print("Most common contract and service choices, measured one at a time:")
    for field, label in {"contract": "Contract", **SERVICES}.items():
        counts = Counter(customer[field] for customer in loyal if customer[field] is not None)
        if counts:
            value, count = counts.most_common(1)[0]
            print(f"  {label}: {value.replace('_', ' ')} ({count / sum(counts.values()):.1%})")


def main():
    customers = [customer for customer in load_customers(DATA)
                 if customer["churn"] in {"Yes", "No"}]
    show_churn(customers)
    show_profile(customers)


if __name__ == "__main__":
    main()
