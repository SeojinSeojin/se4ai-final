"""Report the highest monthly bills and churn by household group."""

from collections import defaultdict
from pathlib import Path

import ezr
from demo_telco_01_remember import SERVICES


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = ezr.Tbl(ezr.csv(str(path)))
    columns = {col.txt: col.at for col in customers.cols.values()}
    customer_id, monthly, partner, dependents, churn = (
        columns[name]
        for name in ("customerID", "MonthlyCharges-", "partner", "dependents", "churn")
    )

    print("Which customers pay the highest monthly bills?")
    print("Top five customers by monthly charge, including any ties at fifth place.")
    ranked = sorted(
        (row for row in customers.rows if row[monthly] != "?"),
        key=lambda row: row[monthly],
        reverse=True,
    )
    if ranked:
        cutoff = ranked[min(5, len(ranked)) - 1][monthly]
        for row in ranked:
            if row[monthly] < cutoff:
                break
            services = []
            for name, label in SERVICES.items():
                value = row[columns[name]]
                if value == "Yes":
                    services.append(label)
                elif name == "internetService" and value not in ("No", "?"):
                    services.append(f"{value.replace('_', ' ')} internet")
                elif value == "?":
                    services.append(f"{label} (unknown)")
            print(f"- {row[customer_id]} pays ${row[monthly]:,.2f} per month.")
            print(f"  Services: {', '.join(services) or 'None recorded'}")
    else:
        print("No monthly charges were recorded.")

    print("\nHow does churn differ by partner and dependent status?")
    groups = defaultdict(list)
    for row in customers.rows:
        if all(row[index] in ("Yes", "No") for index in (partner, dependents, churn)):
            groups[row[partner], row[dependents]].append(row[churn])

    print("Share who left in this snapshot, among customers with known status and outcome.")
    labels = {
        ("Yes", "Yes"): "Partner and dependents",
        ("Yes", "No"): "Partner, no dependents",
        ("No", "Yes"): "No partner, with dependents",
        ("No", "No"): "No partner or dependents",
    }
    rates = {}
    for group, label in labels.items():
        outcomes = groups[group]
        if outcomes:
            left = outcomes.count("Yes")
            rates[group] = left / len(outcomes)
            print(f"- {label}: {rates[group]:.1%} ({left:,} of {len(outcomes):,} left)")
        else:
            print(f"- {label}: No customers with known outcomes")

    if len(rates) > 1:
        lowest = min(rates, key=rates.get)
        highest = max(rates, key=rates.get)
        gap = 100 * (rates[highest] - rates[lowest])
        if gap:
            print(f"The highest and lowest observed rates differ by {gap:.1f} percentage points.")
        else:
            print("The observed rates are equal across the groups with known outcomes.")


if __name__ == "__main__":
    main()
