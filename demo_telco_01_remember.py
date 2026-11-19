"""Summarize observed churn and describe customers who stayed."""

from collections import Counter, defaultdict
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
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}

GROUPS = {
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


def group_value(name, value):
    if name == "tenure":
        if value <= 12:
            return "0–12 months"
        if value <= 24:
            return "13–24 months"
        if value <= 48:
            return "25–48 months"
        return "49+ months"
    if name == "SeniorCitizen":
        return "Yes" if value == 1 else "No"
    return value


def display(value):
    return str(value).replace("_", " ")


def print_churn(table, positions, churn_at):
    print("\n1. Which groups have the highest churn rates?")
    print(f"Among groups with at least {MIN_GROUP_SIZE} customers, "
          "these have the highest rates in the file.")
    print("Customers can appear in more than one group. Each group uses one characteristic.")

    ranked = []
    for name, label in GROUPS.items():
        counts = defaultdict(Counter)
        for row in table.rows:
            value = row[positions[name]]
            outcome = row[churn_at]
            if value != "?" and outcome in ("Yes", "No"):
                counts[group_value(name, value)][outcome] += 1

        for value, outcomes in counts.items():
            total = outcomes["Yes"] + outcomes["No"]
            if total >= MIN_GROUP_SIZE:
                churned = outcomes["Yes"]
                ranked.append((churned / total, total, churned, label, value))

    for rate, total, churned, label, value in sorted(ranked, reverse=True)[:10]:
        print(f"  {label} ({display(value)}) — {rate:.1%} ({churned:,} of {total:,} left)")


def print_loyal(table, positions, churn_at):
    loyal = ezr.clone(table, [row for row in table.rows if row[churn_at] == "No"])
    print("\n2. What does a typical loyal customer look like?")
    print(f"Here, loyal means the customer stayed in this snapshot ({len(loyal.rows):,} customers).")
    tenure_at = positions["tenure"]
    tenures = [row[tenure_at] for row in loyal.rows if row[tenure_at] != "?"]
    if tenures:
        print(f"  Median tenure — {median(tenures):g} months")

    for name, label in {"contract": "Contract", **SERVICES}.items():
        column = loyal.cols[positions[name]]
        if column.n:
            value = ezr.mid(column)
            share = column.has[value] / column.n
            print(f"  Most common {label.lower()} — {display(value)} ({share:.1%})")
    print("Percentages are for each item individually among customers with a recorded answer.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    positions = {column.txt: column.at for column in table.cols.values()}
    churn_at = positions["churn"]
    outcomes = table.cols[churn_at].has
    churned = outcomes.get("Yes", 0)
    known = churned + outcomes.get("No", 0)

    print("Customer churn snapshot")
    print(f"Overall, {churned:,} of {known:,} customers left ({churned / known:.1%}).")
    print_churn(table, positions, churn_at)
    print_loyal(table, positions, churn_at)


if __name__ == "__main__":
    main()
