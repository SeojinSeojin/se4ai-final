"""Summarize observed churn and profile customers who stayed."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


def readable(value):
    return str(value).replace("_", " ")


def main():
    path = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    columns = {name: index for index, name in enumerate(source.names)}
    status = columns["churn"]
    known = [row for row in source.rows if row[status] in ("Yes", "No")]
    stayed = [row for row in known if row[status] == "No"]

    print("Which groups have the highest churn rates?")
    if not known:
        print("The file has no known churn outcomes.")
        return

    churned = len(known) - len(stayed)
    print(f"In this snapshot, {churned:,} of {len(known):,} customers left "
          f"({churned / len(known):.1%}).")
    if len(known) < len(source.rows):
        print(f"Excluded {len(source.rows) - len(known):,} customers with unknown churn status.")

    fields = {
        "contract": "Contract",
        "tenure": "Tenure",
        "internetService": "Internet",
        "techSupport": "Tech support",
        "onlineSecurity": "Online security",
        "paymentMethod": "Payment",
    }
    ranked = []
    for field, label in fields.items():
        groups = defaultdict(list)
        for row in known:
            value = row[columns[field]]
            if value == "?":
                continue
            if field == "tenure":
                value = ("0–12 months" if value <= 12 else
                         "13–24 months" if value <= 24 else "25+ months")
            groups[value].append(row[status] == "Yes")
        for value, outcomes in groups.items():
            left = sum(outcomes)
            count = len(outcomes)
            ranked.append((left / count, left, count, label, readable(value)))

    print("Highest rates across contract, tenure, internet, support, security, and payment groups.")
    print("Customers can appear in several groups.")
    for rate, left, count, label, value in sorted(ranked, reverse=True)[:6]:
        print(f"  {label} ({value}) — {rate:.1%} left ({left:,} of {count:,})")

    print("\nWhat does a typical customer who stayed look like?")
    if not stayed:
        print("The file contains no customers recorded as staying.")
        return

    print(f"Profile of the {len(stayed):,} customers recorded as staying in this snapshot.")
    tenure = [row[columns["tenure"]] for row in stayed if row[columns["tenure"]] != "?"]
    if tenure:
        print(f"  Median time with the company — {median(tenure):g} months")
    print("  Most common option for each field, with its share of known answers")
    profile = ezr.clone(source, stayed)
    for field, label in (
        ("contract", "Contract"), ("phoneService", "Phone service"),
        ("multipleLines", "Multiple phone lines"), ("internetService", "Internet"),
        ("onlineSecurity", "Online security"), ("onlineBackup", "Online backup"),
        ("deviceProtection", "Device protection"), ("techSupport", "Tech support"),
        ("streamingTV", "Streaming TV"), ("streamingMovies", "Streaming movies"),
    ):
        col = profile.cols[columns[field]]
        if col.n:
            value = ezr.mid(col)
            print(f"  {label} — {readable(value)} ({col.has[value] / col.n:.1%})")


if __name__ == "__main__":
    main()
