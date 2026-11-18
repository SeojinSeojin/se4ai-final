"""Report the largest monthly bills and observed churn by household group."""

from itertools import product
from pathlib import Path

import ezr
from demo_telco_01_remember import readable


def main():
    path = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    columns = {name: index for index, name in enumerate(source.names)}
    bill = columns["MonthlyCharges-"]
    customer = columns["customerID"]
    internet = columns["internetService"]
    services = {
        "phoneService": "phone service",
        "multipleLines": "multiple phone lines",
        "onlineSecurity": "online security",
        "onlineBackup": "online backup",
        "deviceProtection": "device protection",
        "techSupport": "tech support",
        "streamingTV": "streaming TV",
        "streamingMovies": "streaming movies",
    }

    print("Which customers pay the most each month?")
    ranked = sorted(
        (row for row in source.rows if row[bill] != "?"),
        key=lambda row: (-row[bill], str(row[customer])),
    )
    if ranked:
        print("Top five customers by monthly bill, including any ties at the cutoff.")
        cutoff = ranked[min(5, len(ranked)) - 1][bill]
        for row in ranked:
            if row[bill] < cutoff:
                break
            internet_type = {"No": "no internet", "?": "internet type unknown"}.get(
                row[internet], f"{readable(row[internet])} internet"
            )
            subscribed = [label for field, label in services.items() if row[columns[field]] == "Yes"]
            unknown = [label for field, label in services.items() if row[columns[field]] == "?"]
            print(f"  {row[customer]} — ${row[bill]:,.2f}/month — "
                  + ", ".join([internet_type, *subscribed]))
            if unknown:
                print("    Unknown service status for " + ", ".join(unknown))
    else:
        print("The file has no known monthly bills.")

    print("\nHow often did customers leave, by partner and dependents?")
    print("These rates show the share who left in the dataset.")
    partner, dependents, churn = (columns[field] for field in ("partner", "dependents", "churn"))
    groups = {pair: [] for pair in product(("Yes", "No"), repeat=2)}
    excluded = 0
    for row in source.rows:
        pair = row[partner], row[dependents]
        if pair in groups and row[churn] in ("Yes", "No"):
            groups[pair].append(row[churn] == "Yes")
        else:
            excluded += 1

    for (has_partner, has_dependents), outcomes in groups.items():
        label = f"Partner {has_partner.lower()}, dependents {has_dependents.lower()}"
        if outcomes:
            left, total = sum(outcomes), len(outcomes)
            print(f"  {label} — {left / total:.1%} left ({left:,} of {total:,})")
        else:
            print(f"  {label} — no customers with a known churn outcome")
    if excluded:
        print(f"Excluded {excluded:,} customers with unknown household details or churn status.")


if __name__ == "__main__":
    main()
