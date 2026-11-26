"""Answer two customer retention questions using the telco CSV."""

import csv
from pathlib import Path
from statistics import quantiles


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CONTRACTS = {
    "Month_to_month": "Month-to-month",
    "One_year": "One-year",
    "Two_year": "Two-year",
}


def churn_rate(customers):
    return sum(row["churn"] == "Yes" for row in customers) / len(customers)


def churn_summary(customers):
    left = sum(row["churn"] == "Yes" for row in customers)
    return f"{left:,} of {len(customers):,} left ({left / len(customers):.1%})"


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        customers = list(csv.DictReader(source))

    known_churn = [row for row in customers if row["churn"] in {"Yes", "No"}]
    line_groups = {
        status: [
            row for row in known_churn
            if row["phoneService"] == "Yes" and row["multipleLines"] == status
        ]
        for status in ("No", "Yes")
    }
    single_line = line_groups["No"]
    multiple_lines = line_groups["Yes"]
    difference = (churn_rate(multiple_lines) - churn_rate(single_line)) * 100

    print("1. Are customers with more lines less likely to switch?")
    print(f"   One phone line: {churn_summary(single_line)}.")
    print(f"   Multiple phone lines: {churn_summary(multiple_lines)}.")
    if difference > 0:
        print(f"   No. Customers with multiple lines left {difference:.1f} percentage points more often.")
    elif difference < 0:
        print(f"   Yes. Customers with multiple lines left {-difference:.1f} percentage points less often.")
    else:
        print("   Both groups left at the same rate.")
    print("   The comparison covers phone customers with known line status and uses observed churn.")

    billed = [
        (row, float(row["MonthlyCharges-"]))
        for row in customers
        if row["MonthlyCharges-"].strip() not in {"", "?"}
    ]
    cutoff = quantiles([charge for _, charge in billed], n=4, method="inclusive")[0]
    low_bill = [
        row for row, charge in billed
        if charge <= cutoff and row["churn"] in {"Yes", "No"}
    ]
    by_contract = {
        label: [row for row in low_bill if row["contract"] == contract]
        for contract, label in CONTRACTS.items()
    }
    ranked = sorted(
        ((label, group) for label, group in by_contract.items() if group),
        key=lambda entry: churn_rate(entry[1]),
    )
    best_label, best_group = ranked[0]

    print("\n2. Which customers should be lowest priority for promotions?")
    print(f"   Start with customers on {best_label.lower()} contracts paying ${cutoff:,.2f} a month or less.")
    print(f"   In that group, only {churn_summary(best_group)}.")
    print(f"   Low bills are defined as the bottom quarter, including ties at ${cutoff:,.2f}.")
    print(f"   Across the full file, {churn_summary(known_churn)}.")
    print("   Among customers with low bills, churn by contract was:")
    for label, group in ranked:
        print(f"   - {label}: {churn_summary(group)}.")


if __name__ == "__main__":
    main()
