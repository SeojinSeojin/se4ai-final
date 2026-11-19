"""Summarize observed churn and the customers who stayed."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import load_moot

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

SERVICES = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple lines",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def tenure_group(value):
    months = int(value)
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def display(value):
    return str(value).replace("_", " ")


def print_churn(customers):
    churned = sum(row["churn"] == "Yes" for row in customers)
    print("Which groups have the highest churn rates?")
    print(f"In this snapshot, {churned:,} of {len(customers):,} customers left "
          f"({churned / len(customers):.1%}).")
    fields = {
        "contract": "Contract",
        "tenure": "Tenure",
        "paymentMethod": "Payment method",
        "paperlessBilling": "Paperless billing",
        **SERVICES,
    }
    groups = defaultdict(Counter)
    for row in customers:
        for field, label in fields.items():
            if field in row:
                value = tenure_group(row[field]) if field == "tenure" else row[field]
                groups[label, display(value)][row["churn"]] += 1

    ranked = sorted(groups.items(), key=lambda item: item[1]["Yes"] / sum(item[1].values()),
                    reverse=True)
    print("The five highest rates across contract, tenure, billing and service groups "
          "(customers can appear in several groups).")
    for (label, value), counts in ranked[:5]:
        left, total = counts["Yes"], sum(counts.values())
        print(f"- {label}, {value} — {left / total:.1%} ({left:,} of {total:,} left)")


def print_loyal(customers):
    stayed = [row for row in customers if row["churn"] == "No"]
    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means one of the {len(stayed):,} customers who stayed in this snapshot.")
    months = [int(row["tenure"]) for row in stayed if "tenure" in row]
    if months:
        print(f"- Median time as a customer was {median(months):g} months.")
    print("Most common recorded contract and service choices among customers who stayed.")
    for field, label in {"contract": "Contract", **SERVICES}.items():
        choices = Counter(row[field] for row in stayed if field in row)
        if choices:
            value, count = choices.most_common(1)[0]
            print(f"- {label}, {display(value)} ({count / sum(choices.values()):.1%})")


def main():
    customers = [row for _, row in load_moot(DATA) if row.get("churn") in ("Yes", "No")]
    print_churn(customers)
    print_loyal(customers)


if __name__ == "__main__":
    main()
