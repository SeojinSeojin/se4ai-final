"""Describe observed churn and customers who stayed in the Telco CSV."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
TENURE_BANDS = ("0–6 months", "7–12 months", "13–24 months", "25+ months")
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
GROUP_FIELDS = {
    "contract": "Contract",
    "tenure": "Tenure",
    "internetService": "Internet",
    "paymentMethod": "Payment",
    "paperlessBilling": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "gender": "Gender",
    "partner": "Partner",
    "dependents": "Dependents",
    **SERVICES,
}
DISPLAY = {
    "Fiber_optic": "Fiber optic",
    "Month_to_month": "Month-to-month",
    "One_year": "One year",
    "Two_year": "Two years",
    "No_internet_service": "No internet service",
    "No_phone_service": "No phone service",
}


def display(value):
    return DISPLAY.get(value, str(value).replace("_", " "))


def group_value(field, value):
    if field == "tenure":
        return TENURE_BANDS[sum(value > limit for limit in (6, 12, 24))]
    if field == "SeniorCitizen":
        return {0: "No", 1: "Yes"}[value]
    return display(value)


def churn_groups(customers):
    groups = defaultdict(Counter)
    for customer in customers:
        labels = [
            f"{label} = {group_value(field, customer[field])}"
            for field, label in GROUP_FIELDS.items()
            if customer[field] != "?"
        ]
        for size in (1, 2):
            for group in combinations(labels, size):
                groups[group][customer["churn"]] += 1

    print("\nHighest observed churn rates")
    print(f"Each group has at least {MIN_GROUP_SIZE} customers. Groups can overlap.")
    for size, heading in ((1, "One characteristic"), (2, "Two characteristics")):
        ranked = []
        for group, outcomes in groups.items():
            total = outcomes.total()
            if len(group) == size and total >= MIN_GROUP_SIZE:
                left = outcomes["Yes"]
                ranked.append((left / total, total, left, group))
        print(f"\n{heading}")
        for rate, total, left, group in sorted(ranked, reverse=True)[:5]:
            print(f"  {' / '.join(group)} — {rate:.1%} ({left:,} of {total:,} left)")


def loyal_profile(loyal):
    print(f"\nTypical customer who stayed ({len(loyal):,} customers)")
    tenure = [row["tenure"] for row in loyal if row["tenure"] != "?"]
    print(f"  Median tenure was {median(tenure):g} months." if tenure else
          "  Median tenure unavailable.")

    for field, label in (("contract", "Contract"), ("internetService", "Internet")):
        counts = Counter(row[field] for row in loyal if row[field] != "?")
        if counts:
            breakdown = ", ".join(
                f"{'No internet' if field == 'internetService' and value == 'No' else display(value)}"
                f" {count / counts.total():.1%}"
                for value, count in counts.most_common()
            )
            print(f"  {label} — {breakdown}")

    print("  Share of customers who stayed and had each service")
    for field, label in SERVICES.items():
        counts = Counter(row[field] for row in loyal if row[field] != "?")
        if counts:
            print(f"    {label} — {counts['Yes'] / counts.total():.1%}")


def main():
    rows = ezr.csv(str(DATA))
    headers = next(rows)
    columns = {
        name: index for index, name in enumerate(headers) if not name.endswith("X")
    }
    fields = (*GROUP_FIELDS, "churn")
    customers = [
        {field: row[columns[field]] for field in fields}
        for row in rows
        if row[columns["churn"]] in ("Yes", "No")
    ]
    loyal = [row for row in customers if row["churn"] == "No"]
    left = len(customers) - len(loyal)
    print("Customer churn in the supplied snapshot")
    print(f"Overall, {left:,} of {len(customers):,} customers left "
          f"({left / len(customers):.1%}).")
    churn_groups(customers)
    loyal_profile(loyal)


if __name__ == "__main__":
    main()
