"""Summarize churn and retained customers in the telecom snapshot."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from demo_marketing_01_remember import read_moot

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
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
PROFILE = {"contract": "Contract", **SERVICES}
SEGMENTS = {
    **PROFILE,
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    "tenureBand": "Time as a customer",
}


def display(value):
    return {"Yes": "yes", "No": "no", 0: "no", 1: "yes",
            "Month_to_month": "month-to-month"}.get(value, str(value).replace("_", " "))


def print_churn(rows):
    groups = defaultdict(Counter)
    for row in rows:
        for field, label in SEGMENTS.items():
            value = row[field]
            if value is not None:
                groups[label, display(value)][row["churn"]] += 1

    churned = sum(row["churn"] == "Yes" for row in rows)
    print("Which groups had the highest churn in the data?")
    print(f"Overall, {churned:,} of {len(rows):,} customers left ({churned / len(rows):.1%}).")
    print("The eight highest rates below compare one customer characteristic at a time.")
    print("Groups can overlap.")
    ranked = sorted(
        groups.items(),
        key=lambda group: (-group[1]["Yes"] / sum(group[1].values()), group[0]),
    )
    for (label, value), counts in ranked[:8]:
        left, total = counts["Yes"], sum(counts.values())
        print(f"  {label} ({value}) | {left / total:.1%} left ({left:,} of {total:,})")


def print_loyal(rows):
    stayed = [row for row in rows if row["churn"] == "No"]
    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means the customer was recorded as staying ({len(stayed):,} customers).")
    tenure = [row["tenure"] for row in stayed if row["tenure"] is not None]
    if tenure:
        print(f"  Median time as a customer | {median(tenure):g} months")
    print("  Most common contract and service choices among customers who stayed")
    for field, label in PROFILE.items():
        counts = Counter(row[field] for row in stayed if row[field] is not None)
        if counts:
            value, count = counts.most_common(1)[0]
            print(f"  {label} | {display(value)} ({count / sum(counts.values()):.1%})")


def main():
    rows = [row for _, row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    for row in rows:
        # Tenure is stored under a lowercase header but represents months.
        tenure = row["tenure"]
        row["tenure"] = None if tenure is None else int(tenure)
        row["tenureBand"] = next(
            (label for end, label in ((12, "0–12 months"), (24, "13–24 months"),
                                      (48, "25–48 months"), (float("inf"), "49+ months"))
             if row["tenure"] is not None and row["tenure"] <= end),
            None,
        )
    print_churn(rows)
    print_loyal(rows)


if __name__ == "__main__":
    main()
