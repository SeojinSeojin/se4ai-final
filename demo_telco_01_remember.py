"""Summarize observed churn and describe customers who stayed."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
GROUPS = {
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    "tenure": "Time with us",
    "contract": "Contract",
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
    "paperlessBilling": "Paperless billing",
    "paymentMethod": "Payment method",
}
INTERNET_ADDONS = (
    "onlineSecurity", "onlineBackup", "deviceProtection",
    "techSupport", "streamingTV", "streamingMovies",
)
TENURE_BANDS = ((12, "0–12 months"), (24, "13–24 months"),
                (48, "25–48 months"), (float("inf"), "49+ months"))


def display(value):
    return value.replace("Month_to_month", "Month-to-month").replace("_", " ")


def group_value(customer, field):
    value = customer[field]
    if value in ("", "?"):
        return None
    if field == "tenure":
        return next(label for limit, label in TENURE_BANDS if int(value) <= limit)
    if field == "SeniorCitizen":
        return {"0": "No", "1": "Yes"}[value]
    return display(value)


def ranked_groups(customers, fields):
    totals = Counter()
    departures = Counter()
    for customer in customers:
        group = tuple(group_value(customer, field) for field in fields)
        if None in group:
            continue
        totals[group] += 1
        departures[group] += customer["churn"] == "Yes"
    return sorted(
        ((departures[group] / total, departures[group], total, group)
         for group, total in totals.items()),
        key=lambda row: (-row[0], -row[1], row[3]),
    )


def print_groups(rows, fields, limit):
    for rate, departed, total, group in rows[:limit]:
        label = " / ".join(f"{GROUPS[field]} = {value}"
                           for field, value in zip(fields, group))
        print(f"  {label} — {rate:.1%} ({departed:,} of {total:,} left)")


def print_typical(customers, field):
    counts = Counter(
        value for customer in customers
        if (value := group_value(customer, field)) is not None
    )
    if counts:
        value, count = counts.most_common(1)[0]
        print(f"  {GROUPS[field]} — {value} ({count / sum(counts.values()):.1%})")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [row for row in csv.DictReader(source)
                     if row["churn"] in {"Yes", "No"}]
    stayed = [row for row in customers if row["churn"] == "No"]
    departed = len(customers) - len(stayed)

    print("Which groups have the highest churn rates?")
    print(f"Overall, {departed:,} of {len(customers):,} customers left "
          f"({departed / len(customers):.1%}) in the supplied snapshot.")
    fields = [(field,) for field in GROUPS]
    single_groups = [
        (row, group_fields)
        for group_fields in fields
        for row in ranked_groups(customers, group_fields)
    ]
    single_groups.sort(key=lambda item: (-item[0][0], -item[0][1], item[1]))
    print("Highest rates across individual customer characteristics:")
    for row, group_fields in single_groups[:8]:
        print_groups([row], group_fields, 1)

    contract_tenure = ("contract", "tenure")
    print("\nHighest rates by contract and time with us "
          "(groups with at least 100 customers):")
    groups = [row for row in ranked_groups(customers, contract_tenure)
              if row[2] >= 100]
    print_groups(groups, contract_tenure, 4)
    print("Customers can appear in several groups above.")

    print("\nWhat does a typical loyal customer look like?")
    print(f"Among the {len(stayed):,} customers who stayed, "
          "these were the most common choices for each item:")
    print_typical(stayed, "contract")
    tenures = [int(row["tenure"]) for row in stayed if row["tenure"] not in ("", "?")]
    print(f"  Median time with us — {median(tenures):g} months")
    for field in ("phoneService", "internetService"):
        print_typical(stayed, field)
    phone_customers = [row for row in stayed if row["phoneService"] == "Yes"]
    print("Among customers who stayed and had phone service:")
    print_typical(phone_customers, "multipleLines")
    internet_customers = [row for row in stayed if row["internetService"] in {"DSL", "Fiber_optic"}]
    print("Among customers who stayed and had internet service:")
    for field in INTERNET_ADDONS:
        print_typical(internet_customers, field)


if __name__ == "__main__":
    main()
