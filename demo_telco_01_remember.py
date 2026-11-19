"""Describe churn in the supplied telco customer snapshot."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = {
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
CHURN_GROUPS = {
    "contract": "Contract",
    "tenure": "Time as a customer",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "techSupport": "Tech support",
    "paymentMethod": "Payment method",
}


def readable(value):
    return str(value).replace("_", " ").replace("Month to month", "Month-to-month")


def tenure_band(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: col.at for col in table.cols.values()}
    churn_at = columns["churn"]
    rows = [row for row in table.rows if row[churn_at] in ("Yes", "No")]
    loyal = [row for row in rows if row[churn_at] == "No"]
    churned = len(rows) - len(loyal)

    print("Which groups have the highest churn rates?")
    print(f"Overall, {churned:,} of {len(rows):,} customers in the snapshot "
          f"left ({churned / len(rows):.1%}).")
    groups = defaultdict(ezr.Sym)
    for row in rows:
        for field, label in CHURN_GROUPS.items():
            value = row[columns[field]]
            if value in ("?", ""):
                continue
            if field == "tenure":
                value = tenure_band(value)
            ezr.add(groups[label, readable(value)], row[churn_at])

    ranked = []
    for (label, value), counts in groups.items():
        left = counts.has.get("Yes", 0)
        ranked.append((left / counts.n, counts.n, label, value, left))
    print("Highest rates across contract, tenure, internet, security, support, and payment groups:")
    for rate, total, label, value, left in sorted(ranked, reverse=True)[:6]:
        print(f"  {label} · {value} — {rate:.1%} ({left:,} of {total:,} left)")
    print("Customers can appear in more than one group.")

    print("\nWhat does a typical customer who stayed look like?")
    print(f"Among the {len(loyal):,} customers who stayed, the median time "
          f"as a customer was {median(row[columns['tenure']] for row in loyal if row[columns['tenure']] not in ('?', '')):g} months.")
    print("Most common contract and service choices among those who stayed:")
    for field, label in {"contract": "Contract", **SERVICES}.items():
        counts = ezr.Sym()
        for row in loyal:
            value = row[columns[field]]
            if value != "":
                ezr.add(counts, value)
        choice = ezr.mid(counts)
        share = counts.has[choice] / counts.n
        print(f"  {label} — {readable(choice)} ({share:.1%})")


if __name__ == "__main__":
    main()
