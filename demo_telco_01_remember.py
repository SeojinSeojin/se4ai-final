"""Summarize observed churn and the profile of customers who stayed."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
GROUP_FIELDS = {
    "contract": "Contract",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "partner": "Partner on record",
    "dependents": "Dependents",
    "gender": "Gender",
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}
ADD_ONS = ("onlineSecurity", "onlineBackup", "deviceProtection", "techSupport",
           "streamingTV", "streamingMovies")


def tenure_group(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def display(value):
    return value.replace("_", " ")


def print_top_groups(customers):
    groups = defaultdict(Counter)
    for row in customers:
        for field, label in GROUP_FIELDS.items():
            value = row[field]
            if value is not None:
                if field == "SeniorCitizen":
                    value = {0.0: "No", 1.0: "Yes"}[value]
                groups[label, value][row["churn"]] += 1
        if row["tenure"] is not None:
            groups["Tenure", tenure_group(int(row["tenure"]))][row["churn"]] += 1

    ranked = []
    for (label, value), counts in groups.items():
        total = counts.total()
        if total >= MIN_GROUP_SIZE:
            ranked.append((counts["Yes"] / total, counts["Yes"], total, label, value))

    print("Which groups have the highest churn rates?")
    churned = sum(row["churn"] == "Yes" for row in customers)
    print(f"Overall, {churned:,} of {len(customers):,} customers left "
          f"({churned / len(customers):.1%}) in this dataset.")
    print(f"Highest observed rates among groups with at least {MIN_GROUP_SIZE} customers:")
    for rate, left, total, label, value in sorted(ranked, reverse=True)[:8]:
        print(f"  {label} — {display(value)}: {rate:.1%} ({left:,} of {total:,} left)")
    print("Customers can appear in several groups. These rates describe the dataset snapshot.")


def print_loyal_profile(customers):
    stayed = [row for row in customers if row["churn"] == "No"]
    print("\nWhat does a typical loyal customer look like?")
    print(f"Among the {len(stayed):,} customers who stayed:")
    for field in ("contract", "phoneService", "multipleLines", "internetService"):
        counts = Counter(row[field] for row in stayed if row[field] is not None)
        value, count = counts.most_common(1)[0]
        print(f"  {GROUP_FIELDS[field]}: {display(value)} was most common "
              f"({count / counts.total():.1%}).")

    months = median(int(row["tenure"]) for row in stayed if row["tenure"] is not None)
    print(f"  Tenure: {months:g} months at the midpoint.")
    internet_users = [
        row for row in stayed if row["internetService"] not in (None, "No")
    ]
    print("  Among customers who stayed and had internet, the share using each add-on was:")
    for field in ADD_ONS:
        counts = Counter(row[field] for row in internet_users if row[field] is not None)
        print(f"    {GROUP_FIELDS[field]}: {counts['Yes'] / counts.total():.1%}")
    print("  The most common choices describe each feature separately.")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = []
        for raw in csv.DictReader(source):
            row = {}
            for name, raw_value in raw.items():
                if name.endswith("X"):
                    continue
                value = raw_value.strip()
                if value in ("?", ""):
                    row[name] = None
                elif name[0].isupper():
                    row[name] = float(value)
                else:
                    row[name] = value
            if row["churn"] in ("Yes", "No"):
                customers.append(row)

    print_top_groups(customers)
    print_loyal_profile(customers)


if __name__ == "__main__":
    main()
