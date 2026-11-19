"""Report the largest monthly bills and observed churn by household group."""

from collections import Counter
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def show_highest_bills(rows, column, limit=10):
    monthly = column["MonthlyCharges-"]
    billed = sorted(
        (row for row in rows if row[monthly] != "?"),
        key=lambda row: (-row[monthly], row[column["customerID"]]),
    )
    print(f"Highest monthly bills (top {limit}, including ties)")
    if not billed:
        print("No monthly bills were recorded.")
        return

    cutoff = billed[min(limit, len(billed)) - 1][monthly]
    for row in billed:
        if row[monthly] < cutoff:
            break
        phone = {"Yes": "phone", "No": "no phone"}.get(
            row[column["phoneService"]], "phone service unknown"
        )
        if row[column["multipleLines"]] == "Yes":
            phone += " with multiple lines"
        internet_value = row[column["internetService"]]
        internet = {"Fiber_optic": "fiber optic internet", "DSL": "DSL internet",
                    "No": "no internet", "?": "internet service unknown"}[internet_value]
        add_ons = [label for name, label in ADD_ONS.items() if row[column[name]] == "Yes"]
        services = ", ".join([phone, internet, *add_ons])
        print(f"  {row[column['customerID']]}  ${row[monthly]:,.2f}/month  {services}")


def show_household_churn(rows, column):
    counts = Counter(
        (row[column["partner"]], row[column["dependents"]], row[column["churn"]])
        for row in rows
    )
    print("\nObserved churn by partner and dependent status")
    print(f"  {'Partner':<9}{'Dependents':<12}{'Left / total':>14}{'Churn rate':>13}")
    included = 0
    rates = {}
    for partner in ("Yes", "No"):
        for dependents in ("Yes", "No"):
            left = counts[partner, dependents, "Yes"]
            total = left + counts[partner, dependents, "No"]
            included += total
            rate = f"{left / total:.1%}" if total else "Unavailable"
            print(f"  {partner:<9}{dependents:<12}{f'{left:,} / {total:,}':>14}{rate:>13}")
            if total:
                rates[partner, dependents] = left / total

    for partner, label in (("Yes", "with a partner"), ("No", "without a partner")):
        if (partner, "Yes") in rates and (partner, "No") in rates:
            difference = 100 * (rates[partner, "Yes"] - rates[partner, "No"])
            direction = "lower" if difference < 0 else "higher"
            comparison = (
                f"{abs(difference):.1f} percentage points {direction}"
                if difference else "the same"
            )
            print(f"  Among customers {label}, churn was {comparison} "
                  "for those with dependents than for those without."
                  if difference else
                  f"  Among customers {label}, churn rates were the same "
                  "with and without dependents.")
    if included < len(rows):
        print(f"  Excluded {len(rows) - included:,} customers with missing or "
              "unrecognized household or churn status.")
    print("  These rates describe what happened in the data. Other customer "
          "differences may help explain the gaps.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    column = {name: index for index, name in enumerate(table.names)}
    show_highest_bills(table.rows, column)
    show_household_churn(table.rows, column)


if __name__ == "__main__":
    main()
