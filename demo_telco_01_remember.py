"""Summarize observed churn and the profile of customers who stayed."""

from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
SERVICES = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "TV streaming",
    "streamingMovies": "Movie streaming",
}
GROUP_FIELDS = {
    "contract": "Contract",
    "tenure": "Tenure",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "gender": "Gender",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    **SERVICES,
}


def tenure_band(months):
    if months < 12:
        return "Under 12 months"
    if months < 24:
        return "12–23 months"
    return "24 months or more"


def display(value):
    if value == "Fiber_optic":
        return "Fiber optic"
    if value == "Month_to_month":
        return "Month-to-month"
    return str(value).replace("_", " ")


def churn_groups(table, positions, churn_at):
    groups = []
    for field, label in GROUP_FIELDS.items():
        counts = {}
        for row in table.rows:
            value, churn = row[positions[field]], row[churn_at]
            if value == "?" or churn not in ("Yes", "No"):
                continue
            if field == "tenure":
                value = tenure_band(value)
            elif field == "SeniorCitizen":
                value = {0: "No", 1: "Yes"}[value]
            if value not in counts:
                counts[value] = ezr.Sym()
            ezr.add(counts[value], churn)
        for value, outcomes in counts.items():
            if outcomes.n >= MIN_GROUP_SIZE:
                churned = outcomes.has.get("Yes", 0)
                groups.append((churned / outcomes.n, label, display(value), churned, outcomes.n))
    return sorted(groups, key=lambda group: (-group[0], -group[4], group[1], group[2]))


def print_mode(table, at, label):
    column = table.cols[at]
    if column.n:
        value = ezr.mid(column)
        print(f"  {label} — {display(value)} ({column.has[value] / column.n:.1%})")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    positions = {column.txt: at for at, column in table.cols.items()}
    churn_at = positions["churn"]
    outcomes = table.cols[churn_at].has
    churned, stayed = outcomes.get("Yes", 0), outcomes.get("No", 0)
    total = churned + stayed

    print("1. Which groups have the highest churn rates?")
    print(f"In this dataset, {churned:,} of {total:,} customers with a known outcome "
          f"left ({churned / total:.1%}).")
    print(f"Five highest rates among groups with at least {MIN_GROUP_SIZE} customers. "
          "Groups can overlap.")
    for rate, label, value, count, size in churn_groups(table, positions, churn_at)[:5]:
        print(f"  {label} — {value}: {rate:.1%} ({count:,} of {size:,} left)")

    loyal_rows = [row for row in table.rows if row[churn_at] == "No"]
    loyal = ezr.clone(table, loyal_rows)
    tenure_at = positions["tenure"]
    tenures = [row[tenure_at] for row in loyal_rows if row[tenure_at] != "?"]
    print(f"\n2. What does a typical loyal customer look like?")
    print(f"Among the {stayed:,} customers who stayed, these are the most common "
          "answers for each item. Percentages use customers with a known answer.")
    print_mode(loyal, positions["contract"], "Contract")
    print(f"  Tenure — {median(tenures):g} months (median)")
    for field, label in SERVICES.items():
        print_mode(loyal, positions[field], label)


if __name__ == "__main__":
    main()
