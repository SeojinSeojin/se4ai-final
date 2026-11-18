"""Report the highest monthly bills and observed churn by household group."""

from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL_COUNT = 10
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}
HOUSEHOLDS = {
    ("Yes", "Yes"): "Partner and dependents",
    ("Yes", "No"): "Partner, no dependents",
    ("No", "Yes"): "No partner, dependents",
    ("No", "No"): "No partner or dependents",
}


def describe_services(row, columns):
    phone = {
        "Yes": "phone (multiple lines)" if row[columns["multipleLines"]] == "Yes" else "phone",
        "No": "no phone",
        "?": "phone status unknown",
    }[row[columns["phoneService"]]]
    internet = row[columns["internetService"]]
    internet = {
        "Fiber_optic": "fiber-optic internet",
        "DSL": "DSL internet",
        "No": "no internet",
        "?": "internet status unknown",
    }.get(internet, internet)
    add_ons = [label for name, label in ADD_ONS.items() if row[columns[name]] == "Yes"]
    return ", ".join([phone, internet, *add_ons])


def report_bills(rows, columns):
    charge = columns["MonthlyCharges-"]
    customer = columns["customerID"]
    ranked = sorted(
        (row for row in rows if row[charge] != "?"),
        key=lambda row: (-row[charge], row[customer]),
    )
    print("Which customers have the highest monthly bills?")
    if not ranked:
        print("No monthly bills are available.")
        return

    cutoff = ranked[min(BILL_COUNT, len(ranked)) - 1][charge]
    print(f"Top {min(BILL_COUNT, len(ranked))} customers by monthly charge, including any ties.")
    print("Customer ID  | Monthly bill | Services")
    for row in ranked:
        if row[charge] < cutoff:
            break
        bill = f"${row[charge]:,.2f}"
        print(f"{row[customer]:12} | {bill:>12} | {describe_services(row, columns)}")


def report_churn(rows, columns):
    partner, dependents, churn = (columns[name] for name in ("partner", "dependents", "churn"))
    counts = {group: ezr.Sym("churn") for group in HOUSEHOLDS}
    excluded = 0
    for row in rows:
        group = (row[partner], row[dependents])
        if group in counts and row[churn] in ("Yes", "No"):
            ezr.add(counts[group], row[churn])
        else:
            excluded += 1

    print("\nHow does churn vary by partner and dependent status?")
    print(f"{'Household':25} {'Left':>6} {'Customers':>10} {'Churn rate':>11}")
    rates = {}
    for group, label in HOUSEHOLDS.items():
        count = counts[group]
        left = count.has.get("Yes", 0)
        rate_text = "n/a"
        if count.n:
            rates[group] = left / count.n
            rate_text = f"{rates[group]:.1%}"
        print(f"{label:25} {left:6,} {count.n:10,} {rate_text:>11}")

    if excluded:
        print(f"Excluded {excluded:,} customers without a known household group or churn status.")
    if len(rates) > 1:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = (rates[highest] - rates[lowest]) * 100
        if gap:
            print(
                f"The highest churn rate was in the {HOUSEHOLDS[highest].lower()} group. "
                f"It was {gap:.1f} percentage points above the lowest rate, "
                f"in the {HOUSEHOLDS[lowest].lower()} group."
            )
    print("These rates show the share of customers who left in each group in this dataset.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: col.at for col in table.cols.values()}
    report_bills(table.rows, columns)
    report_churn(table.rows, columns)


if __name__ == "__main__":
    main()
