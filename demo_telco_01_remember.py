"""Describe churn and retained customers in the supplied telecom snapshot."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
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
    "internetService": "Internet",
    "paymentMethod": "Payment",
    "SeniorCitizen": "Senior citizen",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    "paperlessBilling": "Paperless billing",
    **SERVICES,
}


def clean(row):
    result = {}
    for header, raw in row.items():
        value = raw.strip()
        if header.endswith("X") or value in ("", "?"):
            continue
        name = header.rstrip("+-")
        result[name] = float(value) if name[0].isupper() else value
    return result


def tenure_band(months):
    if months <= 6:
        return "0–6 months"
    if months <= 12:
        return "7–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def group_value(row, field):
    value = row.get(field)
    if value is None:
        return None
    if field == "tenure":
        return tenure_band(int(value))
    if field == "SeniorCitizen":
        return "Yes" if value == 1 else "No"
    return value.replace("_", " ")


def show_churn(customers):
    churned = sum(row["churn"] == "Yes" for row in customers)
    print("Which groups have the highest churn rates?")
    print(f"Overall in this dataset: {churned:,} of {len(customers):,} "
          f"customers left ({churned / len(customers):.1%}).")
    results = []
    for field, label in GROUPS.items():
        totals = Counter()
        losses = Counter()
        for row in customers:
            value = group_value(row, field)
            if value is not None:
                totals[value] += 1
                losses[value] += row["churn"] == "Yes"
        for value, count in totals.items():
            if count >= 100:
                results.append((losses[value] / count, losses[value], count, label, value))

    print("Highest rates among groups with at least 100 customers:")
    for rate, lost, count, label, value in sorted(results, reverse=True)[:10]:
        print(f"  {label} — {value}: {rate:.1%} ({lost:,} of {count:,} left)")
    print("Customers can appear in several groups. The counts show how many "
          "customers left in each group.")


def show_loyal(customers):
    stayed = [row for row in customers if row["churn"] == "No"]
    print(f"\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means the customer stayed in this dataset ({len(stayed):,} customers).")
    for field in ("contract", "internetService"):
        counts = Counter(group_value(row, field) for row in stayed if field in row)
        if counts:
            value, count = counts.most_common(1)[0]
            print(f"  Most common {GROUPS[field].lower()}: {value} "
                  f"({count / counts.total():.1%}).")
    tenures = [int(row["tenure"]) for row in stayed if "tenure" in row]
    if tenures:
        print(f"  Median tenure: {median(tenures):g} months.")
    print("  Share of customers who stayed and had each service:")
    for field, label in SERVICES.items():
        counts = Counter(row[field] for row in stayed if field in row)
        if counts:
            print(f"    {label}: {counts['Yes'] / counts.total():.1%}")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [row for raw in csv.DictReader(source)
                     if (row := clean(raw)).get("churn") in ("Yes", "No")]
    show_churn(customers)
    show_loyal(customers)


if __name__ == "__main__":
    main()
