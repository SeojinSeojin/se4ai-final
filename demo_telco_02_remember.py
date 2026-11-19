"""Report the highest monthly bills and observed churn by household group."""

from collections import Counter, defaultdict
from pathlib import Path

import ezr
from demo_telco_01_remember import SERVICES, readable


def service_summary(row):
    internet = {
        "No": "No internet service",
        "?": "Internet service unknown",
    }.get(row["internetService"], readable(row["internetService"]) + " internet")
    active = [label for field, label in SERVICES.items() if row[field] == "Yes"]
    return ", ".join([internet, *active])


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = next(source)
    billed = []
    households = defaultdict(Counter)
    for values in source:
        row = {name: value for name, value in zip(columns, values)
               if not name.endswith("X")}
        if row["MonthlyCharges-"] != "?":
            billed.append(row)
        household = row["partner"], row["dependents"]
        if "?" not in household and row["churn"] in ("Yes", "No"):
            households[household][row["churn"]] += 1

    print("Which customers pay the highest monthly bills?")
    billed.sort(key=lambda row: row["MonthlyCharges-"], reverse=True)
    if billed:
        cutoff = billed[min(10, len(billed)) - 1]["MonthlyCharges-"]
        print("Top 10 recorded monthly bills, including any ties at the cutoff.")
        for row in billed:
            charge = row["MonthlyCharges-"]
            if charge < cutoff:
                break
            print(f"  {row['customerID']} — ${charge:,.2f}/month — {service_summary(row)}")
    else:
        print("  No monthly bills were recorded.")

    print("\nHow does churn differ by partner and dependent status?")
    print("The rates show the share who left among customers with known status and outcomes.")
    for household, label in (
        (("Yes", "Yes"), "Partner and dependents"),
        (("Yes", "No"), "Partner, no dependents"),
        (("No", "Yes"), "No partner, dependents"),
        (("No", "No"), "No partner or dependents"),
    ):
        counts = households[household]
        left = counts["Yes"]
        total = sum(counts.values())
        result = f"{left / total:.1%} ({left:,} of {total:,} left)" if total else "No records"
        print(f"  {label} — {result}")


if __name__ == "__main__":
    main()
