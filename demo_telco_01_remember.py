"""Summarize observed churn and the profile of customers who stayed."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
GROUP_FIELDS = {
    "contract": "Contract",
    "tenure": "Tenure",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    "phoneService": "Phone service",
    "onlineSecurity": "Online security",
    "techSupport": "Tech support",
}
INTERNET_ADD_ONS = {
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for raw in csv.DictReader(source):
            customer = {}
            for name, value in raw.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                if value in {"", "?"}:
                    continue
                customer[name.rstrip("+-")] = float(value) if name[0].isupper() else value
            if customer.get("churn") in {"Yes", "No"}:
                # Tenure is symbolic in the header, but these values encode months.
                if "tenure" in customer:
                    customer["tenure"] = int(customer["tenure"])
                yield customer


def tenure_band(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def display(value):
    return value.replace("_", " ")


def rank_groups(customers, definitions, limit):
    groups = {}
    for customer in customers:
        for fields in definitions:
            if any(field not in customer for field in fields):
                continue
            values = [
                tenure_band(customer[field]) if field == "tenure" else display(customer[field])
                for field in fields
            ]
            label = ", ".join(
                f"{GROUP_FIELDS[field]} = {value}" for field, value in zip(fields, values)
            )
            groups.setdefault(label, Counter())[customer["churn"]] += 1

    ranked = []
    for label, counts in groups.items():
        total = counts["Yes"] + counts["No"]
        if total >= MIN_GROUP_SIZE:
            ranked.append((counts["Yes"] / total, total, label, counts["Yes"]))
    for rate, total, label, left in sorted(ranked, reverse=True)[:limit]:
        print(f"  {rate:5.1%}  {label} ({left:,} of {total:,} left)")


def describe_service(customers, field, label):
    counts = Counter(customer[field] for customer in customers if field in customer)
    total = sum(counts.values())
    if total:
        breakdown = ", ".join(
            f"{display(value)} {count / total:.1%}" for value, count in counts.most_common()
        )
        print(f"  {label} — {breakdown} (among {total:,} with a recorded answer)")


def main():
    customers = list(load_customers())
    stayed = [customer for customer in customers if customer["churn"] == "No"]
    left = len(customers) - len(stayed)
    print("1. Which groups had the highest churn in this dataset?")
    print(f"Overall, {left:,} of {len(customers):,} customers left ({left / len(customers):.1%}).")
    print(f"Highest rates by individual characteristic (at least {MIN_GROUP_SIZE} customers per group):")
    rank_groups(customers, [(field,) for field in GROUP_FIELDS], limit=5)
    print("Highest rates when contract and tenure are considered together:")
    rank_groups(customers, [("contract", "tenure")], limit=3)
    print("The groups can overlap. These are observed rates in the supplied data.")

    print(f"\n2. What did customers who stayed look like? ({len(stayed):,} customers)")
    describe_service(stayed, "contract", "Contract")
    months = [customer["tenure"] for customer in stayed if "tenure" in customer]
    if months:
        print(f"  Tenure — median {median(months):g} months")
    describe_service(stayed, "phoneService", "Phone service")
    describe_service(stayed, "multipleLines", "Multiple phone lines")
    describe_service(stayed, "internetService", "Internet service")
    internet_customers = [
        customer for customer in stayed
        if customer.get("internetService") in {"DSL", "Fiber_optic"}
    ]
    print("  Among customers who stayed and had internet, the share using each add-on:")
    for field, label in INTERNET_ADD_ONS.items():
        answers = [customer[field] for customer in internet_customers if field in customer]
        if answers:
            print(f"    {label} — {answers.count('Yes') / len(answers):.1%}")


if __name__ == "__main__":
    main()
