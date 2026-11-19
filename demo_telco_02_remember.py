"""Report the highest monthly bills and observed churn by household group."""

from collections import Counter
from itertools import product
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL_LIMIT = 10
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def describe_services(row, columns):
    phone = row[columns["phoneService"]]
    lines = row[columns["multipleLines"]]
    if phone == "Yes":
        phone_description = {
            "Yes": "multiple phone lines",
            "No": "one phone line",
        }.get(lines, "phone service (line count unknown)")
    else:
        phone_description = "no phone service" if phone == "No" else "phone service unknown"

    internet = row[columns["internetService"]]
    internet_description = {
        "No": "no internet service",
        "?": "internet service unknown",
    }.get(internet, f"{internet.replace('_', ' ')} internet")
    active = [label for name, label in ADD_ONS.items() if row[columns[name]] == "Yes"]
    unknown = [label for name, label in ADD_ONS.items() if row[columns[name]] == "?"]
    services = [phone_description, internet_description, *active]
    if unknown:
        services.append("unknown add-on status for " + ", ".join(unknown))
    elif not active and internet not in ("No", "?"):
        services.append("no listed add-ons")
    return ", ".join(services)


def report_highest_bills(rows, columns):
    charge = columns["MonthlyCharges-"]
    known = sorted(
        (row for row in rows if row[charge] != "?"),
        key=lambda row: row[charge],
        reverse=True,
    )
    print("Which customers pay the highest monthly bills?")
    if not known:
        print("No monthly charges are available.")
        return

    cutoff = known[min(BILL_LIMIT, len(known)) - 1][charge]
    print(f"Top {min(BILL_LIMIT, len(known))} bills, including ties at the cutoff")
    for row in known:
        if row[charge] < cutoff:
            break
        print(f"  {row[columns['customerID']]}  ${row[charge]:,.2f}/month  "
              f"{describe_services(row, columns)}")

    if missing := len(rows) - len(known):
        print(f"Excluded {missing:,} customers with missing monthly charges.")


def report_churn(rows, columns):
    totals = Counter()
    churned = Counter()
    responses = ("No", "Yes")
    for row in rows:
        group = (row[columns["partner"]], row[columns["dependents"]])
        outcome = row[columns["churn"]]
        if all(value in responses for value in (*group, outcome)):
            totals[group] += 1
            churned[group] += outcome == "Yes"

    print("\nHow does churn differ by partner and dependent status?")
    print("Observed share of customers who left in each group")
    rates = {}
    for partner, dependents in product(responses, repeat=2):
        group = (partner, dependents)
        total = totals[group]
        label = f"  Partner {partner.lower()}, dependents {dependents.lower()}"
        if total:
            rates[group] = churned[group] / total
            print(f"{label:<32} {rates[group]:5.1%} ({churned[group]:,} of {total:,})")
        else:
            print(f"{label:<32} no customers with known churn status")

    if len(rates) == 4:
        gap = 100 * (rates["No", "No"] - rates["Yes", "Yes"])
        print(f"Customers with neither a partner nor dependents had a churn rate "
              f"{abs(gap):.1f} percentage points "
              f"{'higher' if gap >= 0 else 'lower'} than customers with both.")
    if missing := len(rows) - sum(totals.values()):
        print(f"Excluded {missing:,} customers with unknown household or churn status.")
    print("These are group averages from the data and do not establish why customers left.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {column.txt: index for index, column in table.cols.items()}
    report_highest_bills(table.rows, columns)
    report_churn(table.rows, columns)


if __name__ == "__main__":
    main()
