"""Summarize recorded telecom churn and the customers who stayed."""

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


def tenure_band(value):
    months = int(value)
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def print_churn(customers):
    print("Which groups have the highest churn in this snapshot?")
    lost = sum(row["churn"] == "Yes" for row in customers)
    print(f"Overall, {lost:,} of {len(customers):,} customers left ({lost / len(customers):.1%}).")
    fields = {
        "contract": "Contract",
        "tenure": "Tenure",
        "paymentMethod": "Payment method",
        **SERVICES,
    }
    rates = []
    for field, label in fields.items():
        groups = defaultdict(list)
        for row in customers:
            value = row[field]
            if value is not None:
                group = tenure_band(value) if field == "tenure" else value.replace("_", " ")
                groups[group].append(row["churn"] == "Yes")
        for group, outcomes in groups.items():
            count = sum(outcomes)
            rates.append((count / len(outcomes), len(outcomes), count, label, group))

    print("Five highest rates across contract, tenure, payment and service groups.")
    print("A customer can appear in more than one group.")
    for rate, size, count, label, group in sorted(rates, reverse=True)[:5]:
        print(f"- {label} ({group}) — {rate:.1%} left ({count:,} of {size:,}).")


def print_loyal_profile(customers):
    stayed = [row for row in customers if row["churn"] == "No"]
    print(f"\nWhat does a typical loyal customer look like?")
    print(f"The profile describes the {len(stayed):,} customers who stayed in this snapshot.")
    tenures = [int(row["tenure"]) for row in stayed if row["tenure"] is not None]
    if tenures:
        print(f"- Tenure — {median(tenures):g} months at the median.")
    for field, label in {"contract": "Contract", **SERVICES}.items():
        counts = Counter(row[field] for row in stayed if row[field] is not None)
        if counts:
            value, count = counts.most_common(1)[0]
            print(f"- {label} — {value.replace('_', ' ')} was most common "
                  f"({count / sum(counts.values()):.1%}).")


if __name__ == "__main__":
    customers = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    print_churn(customers)
    print_loyal_profile(customers)
