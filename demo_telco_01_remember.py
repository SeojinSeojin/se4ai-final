"""Summarize observed churn and describe customers who stayed."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


GROUPS = {
    "contract": "Contract",
    "tenure": "Time as a customer",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "techSupport": "Tech support",
    "onlineSecurity": "Online security",
}

SERVICES = {
    "phoneService": "Phone service",
    "internetService": "Internet service",
    "multipleLines": "Multiple phone lines",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def tenure_band(months):
    if months < 12:
        return "Under 12 months"
    if months < 24:
        return "12–23 months"
    return "24 months or more"


def summarize(values):
    return ezr.adds(values, ezr.Sym())


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    positions = {name: at for at, name in enumerate(next(source))}
    churn = positions["churn"]
    rows = [row for row in source if row[churn] in ("Yes", "No")]
    stayed = [row for row in rows if row[churn] == "No"]
    left = len(rows) - len(stayed)

    print("Which groups have the highest churn rates?")
    print(f"In this customer snapshot, {left:,} of {len(rows):,} customers left "
          f"({left / len(rows):.1%}).")
    rates = []
    for name, label in GROUPS.items():
        groups = defaultdict(list)
        for row in rows:
            value = row[positions[name]]
            if value != "?":
                group = tenure_band(value) if name == "tenure" else value.replace("_", " ")
                groups[group].append(row[churn])
        for group, outcomes in groups.items():
            count = summarize(outcomes)
            churned = count.has.get("Yes", 0)
            rates.append((churned / count.n, churned, count.n, label, group))

    print("Highest observed rates across contract, tenure, internet, payment, "
          "tech support and online security. Customers can appear in several groups.")
    for rate, churned, total, label, group in sorted(rates, reverse=True)[:6]:
        print(f"  {label} — {group} — {rate:.1%} ({churned:,} of {total:,} left)")

    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means the customer stayed in this snapshot ({len(stayed):,} customers).")
    months = [row[positions["tenure"]] for row in stayed if row[positions["tenure"]] != "?"]
    print(f"  Median time as a customer — {median(months):g} months")
    for name, label in {"contract": "Contract", **SERVICES}.items():
        counts = summarize(row[positions[name]] for row in stayed)
        if counts.n:
            common = ezr.mid(counts)
            print(f"  {label} — {common.replace('_', ' ')} "
                  f"({counts.has[common] / counts.n:.1%}, most common)")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
