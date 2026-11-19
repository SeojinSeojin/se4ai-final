"""Describe observed churn and customers who stayed."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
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
MIN_GROUP = 100


def main():
    source = ezr.csv(str(DATA))
    columns = {name: index for index, name in enumerate(next(source))}
    groups = defaultdict(list)
    stayed = []
    outcomes = []
    for row in source:
        churn = row[columns["churn"]]
        if churn not in ("Yes", "No"):
            continue
        left = churn == "Yes"
        outcomes.append(left)
        if not left:
            stayed.append(row)
        contract, tenure = (row[columns[name]] for name in ("contract", "tenure"))
        if contract != "?" and tenure != "?":
            band = "0–12 months" if tenure <= 12 else "13–24 months" if tenure <= 24 else "25+ months"
            groups[contract, band].append(left)

    def rate(values):
        return sum(values) / len(values)

    print("Which groups have the highest churn?")
    print(f"Across the supplied records, {sum(outcomes):,} of {len(outcomes):,} "
          f"customers left ({rate(outcomes):.1%}).")
    print(f"Top five contract and tenure groups with at least {MIN_GROUP} customers "
          "with a recorded churn outcome:")
    ranked = sorted(
        (key for key, values in groups.items() if len(values) >= MIN_GROUP),
        key=lambda key: (-rate(groups[key]), -len(groups[key])),
    )
    for contract, band in ranked[:5]:
        values = groups[contract, band]
        print(f"  {contract.replace('_', '-').capitalize()}, {band} — "
              f"{rate(values):.1%} left ({sum(values):,} of {len(values):,})")

    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means marked as having stayed ({len(stayed):,} customers).")
    tenure = [row[columns["tenure"]] for row in stayed if row[columns["tenure"]] != "?"]
    print(f"  Median time as a customer: {median(tenure):g} months.")
    print("  Most common contract and choices for each service:")
    for name, label in {"contract": "Contract", **SERVICES}.items():
        summary = ezr.adds((row[columns[name]] for row in stayed), ezr.Sym())
        choice = ezr.mid(summary)
        if summary.n:
            share = summary.has[choice] / summary.n
            print(f"    {label}: {choice.replace('_', ' ')} ({share:.1%})")
        else:
            print(f"    {label}: no recorded values")


if __name__ == "__main__":
    main()
