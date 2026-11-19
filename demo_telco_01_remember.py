"""Summarize observed churn and the customers who stayed."""
from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
GROUP_FIELDS = {
    "contract": "Contract",
    "tenure": "Tenure",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "techSupport": "Tech support",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "partner": "Partner",
    "dependents": "Dependents",
}
PROFILE_FIELDS = {
    "contract": "Contract",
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


def tenure_band(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def display(value):
    return str(value).replace("_", " ")


def main():
    rows = ezr.csv(str(DATA))
    headers = next(rows)
    customers = [dict(zip(headers, row)) for row in rows]
    known = [row for row in customers if row["churn"] in ("Yes", "No")]
    stayed = [row for row in known if row["churn"] == "No"]
    churned = len(known) - len(stayed)
    print("Which groups had the highest churn in this customer snapshot?")
    print(f"Overall, {churned:,} of {len(known):,} customers left "
          f"({churned / len(known):.1%}).")
    print(f"Highest rates among groups with at least {MIN_GROUP_SIZE} customers. "
          "Groups can overlap.")

    groups = defaultdict(lambda: [0, 0])
    for row in known:
        for field, label in GROUP_FIELDS.items():
            value = row[field]
            if value == "?":
                continue
            if field == "tenure":
                value = tenure_band(int(value))
            elif field == "SeniorCitizen":
                value = {0: "No", 1: "Yes"}[value]
            counts = groups[label, display(value)]
            counts[0] += row["churn"] == "Yes"
            counts[1] += 1

    ranked = sorted(
        ((left / total, total, left, label, value)
         for (label, value), (left, total) in groups.items()
         if total >= MIN_GROUP_SIZE),
        reverse=True,
    )
    for rate, total, left, label, value in ranked[:8]:
        print(f"  {rate:5.1%}  {label}: {value} ({left:,} of {total:,} left)")

    print("\nWhat did a typical customer who stayed look like?")
    print(f"Among the {len(stayed):,} customers recorded as staying, the median "
          f"tenure was {median(int(row['tenure']) for row in stayed if row['tenure'] != '?'):g} months.")
    print("Most common answer for each item, among customers with a recorded answer:")
    for field, label in PROFILE_FIELDS.items():
        column = ezr.adds((row[field] for row in stayed), ezr.Sym())
        if column.n:
            mode = ezr.mid(column)
            print(f"  {label}: {display(mode)} ({column.has[mode] / column.n:.1%})")


if __name__ == "__main__":
    main()
