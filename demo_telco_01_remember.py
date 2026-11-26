"""Summarize customer churn and retention from the local Telco CSV."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
GROUP_FIELDS = {
    "contract": "Contract",
    "tenure_band": "Time as a customer",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "techSupport": "Tech support",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
    "paperlessBilling": "Paperless billing",
    "paymentMethod": "Payment method",
    "SeniorCitizen": "Senior citizen",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    "gender": "Gender",
}
PROFILE_FIELDS = (
    "contract", "phoneService", "multipleLines", "internetService",
    "onlineSecurity", "onlineBackup", "deviceProtection", "techSupport",
    "streamingTV", "streamingMovies",
)


def tenure_band(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            customer = {}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                if value in ("", "?"):
                    value = None
                elif name[0].isupper():
                    value = float(value)
                customer[name] = value
            # The header marks tenure as symbolic, but its values are month counts.
            months = customer["tenure"]
            customer["tenure"] = int(months) if months is not None else None
            customer["tenure_band"] = tenure_band(int(months)) if months is not None else None
            if customer["churn"] in ("Yes", "No"):
                yield customer


def display_value(field, value):
    if field == "SeniorCitizen":
        return {0: "No", 1: "Yes"}.get(value, str(value))
    return str(value).replace("_(", " (").replace("_", " ")


def main():
    customers = list(read_customers())
    stayed = [customer for customer in customers if customer["churn"] == "No"]
    churned = len(customers) - len(stayed)

    print("Which groups have the highest churn rates?")
    print(f"Overall, {churned:,} of {len(customers):,} customers left "
          f"({churned / len(customers):.1%}) in this dataset.")
    print(f"Highest rates among groups with at least {MIN_GROUP_SIZE} customers "
          "(groups can overlap):")

    totals = Counter()
    departures = Counter()
    for customer in customers:
        for field in GROUP_FIELDS:
            value = customer[field]
            if value is not None:
                group = (field, value)
                totals[group] += 1
                departures[group] += customer["churn"] == "Yes"

    eligible = [group for group, size in totals.items() if size >= MIN_GROUP_SIZE]
    eligible.sort(key=lambda group: (-departures[group] / totals[group], -totals[group]))
    for field, value in eligible[:8]:
        size = totals[field, value]
        left = departures[field, value]
        print(f"  {GROUP_FIELDS[field]} — {display_value(field, value)}: "
              f"{left / size:.1%} ({left:,} of {size:,} left)")

    print("\nWhat does a typical customer who stayed look like?")
    print(f"Among the {len(stayed):,} customers who stayed, the median time "
          f"as a customer was {median(c['tenure'] for c in stayed if c['tenure'] is not None):g} months.")
    print("Most common answer for each item, counting customers with an answer:")
    for field in PROFILE_FIELDS:
        counts = Counter(customer[field] for customer in stayed if customer[field] is not None)
        if counts:
            top_count = max(counts.values())
            values = " / ".join(display_value(field, value) for value, count in counts.items()
                                if count == top_count)
            print(f"  {GROUP_FIELDS[field]}: {values} ({top_count / sum(counts.values()):.1%})")


if __name__ == "__main__":
    main()
