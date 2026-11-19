"""Summarize observed churn and describe customers who stayed."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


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
MIN_GROUP_SIZE = 100


def tenure_band(months):
    if months == "?":
        return months
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    if months <= 48:
        return "25–48 months"
    return "49+ months"


def readable(value):
    return str(value).replace("_", " ")


def main():
    customers = ezr.Tbl(ezr.csv(str(DATA)))
    churn = customers.names.index("churn")
    known = [row for row in customers.rows if row[churn] in ("Yes", "No")]
    stayed = [row for row in known if row[churn] == "No"]
    departed = len(known) - len(stayed)

    print("Which groups have the highest churn rates?")
    print(f"In this data snapshot, {departed:,} of {len(known):,} customers "
          f"left ({departed / len(known):.1%}).")
    print(f"Highest rates across contract, tenure, payment and service groups "
          f"with at least {MIN_GROUP_SIZE} customers. Groups can overlap.")

    groups = {
        "contract": "Contract",
        "tenure": "Tenure",
        "paymentMethod": "Payment method",
        **SERVICES,
    }
    ranked = []
    for name, label in groups.items():
        at = customers.names.index(name)
        outcomes = defaultdict(ezr.Sym)
        for row in known:
            value = tenure_band(row[at]) if name == "tenure" else row[at]
            if value != "?":
                ezr.add(outcomes[value], row[churn])
        for value, counts in outcomes.items():
            if counts.n >= MIN_GROUP_SIZE:
                left = counts.has.get("Yes", 0)
                ranked.append((left / counts.n, left, counts.n, label, value))

    for rate, left, total, label, value in sorted(ranked, reverse=True)[:5]:
        print(f"  {label} — {readable(value)}: {rate:.1%} "
              f"({left:,} of {total:,} left)")

    print("\nWhat does a typical loyal customer look like?")
    print(f"Among the {len(stayed):,} customers who stayed in this snapshot:")
    loyal = ezr.clone(customers, stayed)
    tenure = customers.names.index("tenure")
    months = median(row[tenure] for row in stayed if row[tenure] != "?")
    print(f"  Median tenure: {months:g} months")

    for name, label in {"contract": "Contract", **SERVICES}.items():
        col = loyal.cols[loyal.names.index(name)]
        if name in ("contract", "internetService"):
            typical = ezr.mid(col)
            print(f"  Most common {label.lower()}: {readable(typical)} "
                  f"({col.has[typical] / col.n:.1%})")
        else:
            print(f"  {label}: {col.has.get('Yes', 0) / col.n:.1%} subscribe")
    print("Service shares are based on customers who stayed and have a known "
          "value for that service.")


if __name__ == "__main__":
    main()
