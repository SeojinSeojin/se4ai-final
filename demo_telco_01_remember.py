"""Summarize observed churn and profile customers who stayed."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
GROUPS = {
    "contract": "Contract",
    "tenure": "Tenure",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
}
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


def label(value):
    return str(value).replace("_", " ")


def tenure_band(months):
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def observed_tenure(rows, at):
    return median(row[at] for row in rows if row[at] != "?")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {name: at for at, name in enumerate(table.names)}
    churn_at = columns["churn"]
    known = [row for row in table.rows if row[churn_at] in ("Yes", "No")]
    stayed = [row for row in known if row[churn_at] == "No"]
    left = [row for row in known if row[churn_at] == "Yes"]

    print("Which groups have the highest churn rates?")
    print(f"In this snapshot, {len(left):,} of {len(known):,} customers "
          f"with a recorded outcome left ({len(left) / len(known):.1%}).")
    print("The eight highest rates across contract, tenure, internet service,")
    print("payment method and paperless billing are below. Groups can overlap.")
    ranked = []
    for field, title in GROUPS.items():
        outcomes = defaultdict(ezr.Sym)
        for row in known:
            value = row[columns[field]]
            if value != "?":
                group = tenure_band(value) if field == "tenure" else label(value)
                ezr.add(outcomes[group], row[churn_at])
        for group, outcome in outcomes.items():
            count = outcome.has.get("Yes", 0)
            ranked.append((count / outcome.n, count, outcome.n, title, group))

    for rate, count, total, title, group in sorted(ranked, reverse=True)[:8]:
        print(f"  {rate:5.1%}  {title} — {group} ({count:,} of {total:,} left)")

    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means recorded as having stayed. {len(stayed):,} customers fit.")
    profile = ezr.clone(table, stayed)
    tenure_at = columns["tenure"]
    print(f"  Median tenure was {observed_tenure(stayed, tenure_at):g} months, "
          f"compared with {observed_tenure(left, tenure_at):g} months for customers who left.")
    print("  Most common contract and service choices, with their shares among")
    print("  customers who stayed and had an answer for that item.")
    for field, title in {"contract": "Contract", **SERVICES}.items():
        col = profile.cols[columns[field]]
        if col.n:
            mode = ezr.mid(col)
            print(f"    {title} — {label(mode)} ({col.has[mode] / col.n:.1%})")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
