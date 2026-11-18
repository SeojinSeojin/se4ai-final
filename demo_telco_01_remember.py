"""Describe churn and the customers who stayed in the telco snapshot."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
SERVICE_LABELS = {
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
GROUP_LABELS = {
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    "contract": "Contract",
    "paperlessBilling": "Paperless billing",
    "paymentMethod": "Payment method",
    **SERVICE_LABELS,
}


def display(value):
    return "Fiber optic" if value == "Fiber_optic" else str(value).replace("_", " ")


def tenure_band(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: col for col in table.cols.values()}
    churn_at = columns["churn"].at
    tenure_at = columns["tenure"].at
    known = [row for row in table.rows if row[churn_at] in ("Yes", "No")]
    stayed = [row for row in known if row[churn_at] == "No"]
    churned = len(known) - len(stayed)
    baseline = churned / len(known)

    print("Which groups have the highest churn rates in this snapshot?")
    print(f"Overall, {churned:,} of {len(known):,} customers left ({baseline:.1%}).")
    print(f"Top groups with at least {MIN_GROUP_SIZE} customers and a known churn outcome.")
    print("Each row looks at one customer characteristic. Groups can overlap.")

    groups = defaultdict(Counter)
    for row in known:
        outcome = row[churn_at]
        for name, label in GROUP_LABELS.items():
            value = row[columns[name].at]
            if value != "?":
                if name == "SeniorCitizen":
                    value = {0: "No", 1: "Yes"}[value]
                groups[f"{label} — {display(value)}"][outcome] += 1
        if row[tenure_at] != "?":
            groups[f"Tenure — {tenure_band(row[tenure_at])}"][outcome] += 1

    ranked = []
    for label, counts in groups.items():
        total = counts["Yes"] + counts["No"]
        if total >= MIN_GROUP_SIZE:
            ranked.append((counts["Yes"] / total, total, label, counts["Yes"]))

    print(f"{'Group':<42} {'Churn rate':>10}  {'Left / Customers':>17}")
    for rate, total, label, left in sorted(ranked, key=lambda x: (-x[0], -x[1], x[2]))[:10]:
        print(f"{label:<42} {rate:>10.1%}  {left:>7,} / {total:>7,}")

    print("\nWhat does a typical customer who stayed look like?")
    print(f"Among {len(stayed):,} customers who stayed, median tenure was "
          f"{median(row[tenure_at] for row in stayed if row[tenure_at] != '?'):g} months.")
    loyal_table = ezr.clone(table, stayed)
    for name, label in {"contract": "Contract", **SERVICE_LABELS}.items():
        col = loyal_table.cols[columns[name].at]
        if col.n:
            value = ezr.mid(col)
            print(f"  {label}: {display(value)} ({col.has[value] / col.n:.1%})")
    print("Each line shows the most common answer among customers who stayed "
          "and had a recorded answer for that item.")


if __name__ == "__main__":
    main()
