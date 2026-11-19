"""Summarize observed churn and the customers who stayed."""

from collections import Counter
from pathlib import Path
from statistics import median

import ezr


FIELDS = {
    "contract": "Contract",
    "internetService": "Internet service",
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
}
LABELS = {"Month_to_month": "Month-to-month", "Fiber_optic": "Fiber optic"}


def label(value):
    return LABELS.get(value, str(value).replace("_", " "))


def tenure_band(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))}
    rows = [row for row in source if row[columns["churn"]] in ("Yes", "No")]
    if not rows:
        print("There are no customers with a known churn status.")
        return

    left = [row for row in rows if row[columns["churn"]] == "Yes"]
    stayed = [row for row in rows if row[columns["churn"]] == "No"]
    print("Which groups have the highest churn rates?")
    print(f"Overall in this dataset, {len(left):,} of {len(rows):,} customers "
          f"left ({len(left) / len(rows):.1%}).")
    print("Highest rates across contract, tenure, service, and billing groups.")
    print("Groups can overlap. Each rate uses customers with a known value for that field.")
    rates = []
    for field, title in (("tenure", "Tenure"), *FIELDS.items()):
        index = columns[field]

        def counts(customers):
            return Counter(
                tenure_band(row[index]) if field == "tenure" else row[index]
                for row in customers if row[index] != "?"
            )

        totals = counts(rows)
        departures = counts(left)
        for value, total in totals.items():
            rates.append((departures[value] / total, total, departures[value], title, value))

    for rate, total, departures, title, value in sorted(rates, reverse=True)[:10]:
        print(f"- {title} ({label(value)}) — {rate:.1%} left ({departures:,} of {total:,})")

    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means the customer stayed in this dataset ({len(stayed):,} customers).")
    tenure = [row[columns["tenure"]] for row in stayed if row[columns["tenure"]] != "?"]
    if tenure:
        print(f"- Median time as a customer was {median(tenure):g} months.")

    print("Most common answer for each contract or service field among customers who stayed.")
    for field, title in FIELDS.items():
        if field in {"paymentMethod", "paperlessBilling"}:
            continue
        summary = ezr.adds((row[columns[field]] for row in stayed), ezr.Col(field))
        if summary.n:
            typical = ezr.mid(summary)
            print(f"- {title} — {label(typical)} ({summary.has[typical] / summary.n:.1%})")


if __name__ == "__main__":
    main()
