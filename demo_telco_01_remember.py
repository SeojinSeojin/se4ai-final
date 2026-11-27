"""Summarize observed customer churn and retention for John."""
from collections import Counter, defaultdict
from pathlib import Path

from demo_marketing_01_remember import customers, summarize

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
GROUP_FIELDS = {
    "contract": "Contract",
    "tenure": "Time as a customer",
    "paymentMethod": "Payment method",
    **SERVICES,
}


def tenure_band(months):
    if months < 12:
        return "under 12 months"
    if months < 24:
        return "12 to under 24 months"
    return "24 months or more"


def main():
    rows = [row for _, row in customers(DATA) if row["churn"] in ("Yes", "No")]
    churned = sum(row["churn"] == "Yes" for row in rows)

    print("1. Which groups have the highest churn rates?")
    print(f"In this dataset, {churned:,} of {len(rows):,} customers left ({churned / len(rows):.1%}).")
    print("Highest rates by contract, tenure, payment method or service. Groups can overlap.")
    ranked = []
    for field, label in GROUP_FIELDS.items():
        groups = defaultdict(Counter)
        for row in rows:
            value = row[field]
            if value is not None:
                group = tenure_band(int(value)) if field == "tenure" else value.replace("_", " ")
                groups[group][row["churn"]] += 1
        for group, counts in groups.items():
            left = counts["Yes"]
            total = left + counts["No"]
            ranked.append((left / total, total, left, label, group))

    for rate, total, left, label, group in sorted(ranked, reverse=True)[:8]:
        print(f"  {label} — {group}: {rate:.1%} ({left:,} of {total:,} left)")

    print("\n2. What does a typical loyal customer look like?")
    loyal = [row for row in rows if row["churn"] == "No"]
    tenure = summarize(loyal, lambda row: None if row["tenure"] is None else int(row["tenure"]), "g")
    print(f"Here, loyal means the customer stayed in the dataset ({len(loyal):,} customers).")
    print(f"  Median time as a customer: {tenure} months")
    print("  Most common contract and service choices among customers who stayed:")
    for field, label in {"contract": "Contract", **SERVICES}.items():
        counts = Counter(row[field] for row in loyal if row[field] is not None)
        if counts:
            choice, count = counts.most_common(1)[0]
            print(f"    {label}: {choice.replace('_', ' ')} ({count / sum(counts.values()):.1%})")


if __name__ == "__main__":
    main()
