"""Summarize recorded churn and the customers who stayed."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

from demo_marketing_03_certify import split
from demo_marketing_05_blame import profile

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
GROUP_FIELDS = {
    "contract": "Contract",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "SeniorCitizen": "Senior citizen",
    "techSupport": "Tech support",
    "onlineSecurity": "Online security",
}
SERVICE_FIELDS = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            customer = {}
            for name, value in row.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                customer[name] = (
                    None if value in ("", "?")
                    else float(value) if name[0].isupper()
                    else value
                )
            # Tenure is labeled symbolic in this file but represents months.
            if customer["tenure"] is not None:
                customer["tenure"] = int(customer["tenure"])
            yield customer


def readable(value):
    return {"Month_to_month": "month-to-month", "One_year": "one year",
            "Two_year": "two years", 0: "No", 1: "Yes"}.get(
                value, str(value).replace("_", " ")
            )


def show_churn(customers, left):
    print("Which groups have the highest churn rates?")
    print(f"In this dataset, {left:,} of {len(customers):,} customers with known "
          f"status left ({left / len(customers):.1%}).")

    groups = defaultdict(list)
    for customer in customers:
        for field, label in GROUP_FIELDS.items():
            value = customer[field]
            if value is not None:
                groups[f"{label} – {readable(value)}"].append(customer)

    after_year, first_year = split(customers, "tenure", 12)
    established, second_year = split(after_year, "tenure", 24)
    groups.update({
        "Tenure – under 12 months": first_year,
        "Tenure – 12 to 23 months": second_year,
        "Tenure – 24 months or more": established,
    })
    ranking = []
    for label, members in groups.items():
        if members:
            departed = sum(customer["churn"] == "Yes" for customer in members)
            ranking.append((departed / len(members), len(members), departed, label))

    print("Highest rates across contract, tenure, internet, payment, age and selected add-ons.")
    print("Groups can overlap.")
    for rate, size, departed, label in sorted(ranking, reverse=True)[:8]:
        print(f"  {label} · {rate:.1%} ({departed:,} of {size:,} left)")


def show_loyal(stayed, left):
    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means the {len(stayed):,} customers recorded as staying.")
    profile((stayed, left), "tenure", "Median months as a customer (stayed vs left)")
    for field, label in (("contract", "Most common contract"),
                          ("internetService", "Most common internet service")):
        counts = Counter(c[field] for c in stayed if c[field] is not None)
        if counts:
            value, count = counts.most_common(1)[0]
            print(f"  {label} · {readable(value)} ({count / sum(counts.values()):.1%})")
    print("Share of customers who stayed with each service, among known records.")
    for field, label in SERVICE_FIELDS.items():
        known = [c[field] for c in stayed if c[field] is not None]
        if known:
            share = known.count("Yes") / len(known)
            print(f"  {label} · {share:.1%}")


def main():
    customers = [c for c in read_customers() if c["churn"] in ("Yes", "No")]
    if not customers:
        print("No customer records have a known churn status.")
        return
    stayed = [c for c in customers if c["churn"] == "No"]
    left = [c for c in customers if c["churn"] == "Yes"]
    show_churn(customers, len(left))
    show_loyal(stayed, left)


if __name__ == "__main__":
    main()
