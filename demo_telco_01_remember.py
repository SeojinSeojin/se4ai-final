"""Summarize observed churn and the profile of customers who stayed."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import ezr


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


def readable(value):
    return str(value).replace("_", " ")


def tenure_band(months):
    if months == "?":
        return months
    if months <= 12:
        return "0–12 months"
    if months <= 24:
        return "13–24 months"
    return "25+ months"


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = next(source)
    groups = defaultdict(Counter)
    outcomes = Counter()
    stayed = []

    for values in source:
        row = {name: value for name, value in zip(columns, values)
               if not name.endswith("X")}
        outcome = row["churn"]
        if outcome not in ("Yes", "No"):
            continue
        outcomes[outcome] += 1
        if outcome == "No":
            stayed.append(row)
        for label, value in (
            ("Contract", row["contract"]),
            ("Tenure", tenure_band(row["tenure"])),
            ("Internet", row["internetService"]),
            ("Payment", row["paymentMethod"]),
            ("Tech support", row["techSupport"]),
            ("Online security", row["onlineSecurity"]),
        ):
            if value != "?":
                groups[label, value][outcome] += 1

    print("Which groups have the highest churn rates?")
    total = sum(outcomes.values())
    print(f"In this dataset, {outcomes['Yes']:,} of {total:,} customers left "
          f"({outcomes['Yes'] / total:.1%}).")
    print("Highest rates across the contract, tenure, internet, payment, tech support,")
    print("and online security groups. Customers can appear in more than one group.")
    ranked = sorted(groups.items(),
                    key=lambda item: item[1]["Yes"] / sum(item[1].values()),
                    reverse=True)
    for (label, value), counts in ranked[:8]:
        left = counts["Yes"]
        size = sum(counts.values())
        print(f"  {label} — {readable(value)} — {left / size:.1%} "
              f"({left:,} of {size:,} left)")

    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means the customer was recorded as staying ({len(stayed):,} customers).")
    months = median(row["tenure"] for row in stayed if row["tenure"] != "?")
    print(f"  Median time as a customer — {months:g} months")
    for field, label in (("contract", "contract"), ("internetService", "internet option")):
        summary = ezr.adds((row[field] for row in stayed), ezr.Sym())
        common = ezr.mid(summary)
        print(f"  Most common {label} — {readable(common)} "
              f"({summary.has[common] / summary.n:.1%})")

    print("  Share of customers who stayed and had each service, among known records")
    for field, label in SERVICES.items():
        summary = ezr.adds((row[field] for row in stayed), ezr.Sym())
        share = f"{summary.has.get('Yes', 0) / summary.n:.1%}" if summary.n else "unknown"
        print(f"    {label} — {share}")


if __name__ == "__main__":
    main()
