"""Describe observed churn and the profile of customers who stayed."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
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


def readable(value):
    return str(value).replace("_", " ").replace("Month to month", "Month-to-month")


def tenure_band(months):
    if months < 12:
        return "under 12 months"
    if months < 24:
        return "12–23 months"
    if months < 48:
        return "24–47 months"
    return "48 months or more"


def load_customers():
    source = ezr.csv(str(DATA))
    names = next(source)
    # Customer ID is an identifier. Normalize blank cells to the MOOT missing marker.
    names[names.index("customerID")] = "customerIDX"
    table = ezr.Tbl([names])
    for row in source:
        ezr.addRow(table, ["?" if value == "" else value for value in row])
    return table, {col.txt: col.at for col in table.cols.values()}


def report_churn(customers, columns):
    # Keep the ranking to customer groups John can describe by account or service.
    fields = {
        "contract": "Contract",
        "internetService": "Internet",
        "paymentMethod": "Payment",
        "paperlessBilling": "Paperless billing",
    }
    groups = defaultdict(lambda: ezr.Sym())
    for row in customers:
        churn = row[columns["churn"]]
        for name, label in fields.items():
            value = row[columns[name]]
            if value != "?":
                ezr.add(groups[f"{label} — {readable(value)}"], churn)
        tenure = row[columns["tenure"]]
        if tenure != "?":
            ezr.add(groups[f"Tenure — {tenure_band(tenure)}"], churn)
        if row[columns["internetService"]] not in ("No", "?"):
            for name in ("onlineSecurity", "techSupport"):
                value = row[columns[name]]
                if value != "?":
                    ezr.add(groups[f"{SERVICES[name]} among internet customers — {value}"], churn)

    overall = ezr.adds((row[columns["churn"]] for row in customers), ezr.Sym())
    print("Which customer groups have the highest churn in this snapshot?")
    left = overall.has.get("Yes", 0)
    print(f"Overall, {left:,} of {overall.n:,} customers left ({left / overall.n:.1%}).")
    print(f"Highest rates among the groups examined with at least {MIN_GROUP_SIZE} customers.")
    print("Groups can overlap.")
    ranked = sorted(
        ((label, col.has.get("Yes", 0), col.n)
         for label, col in groups.items() if col.n >= MIN_GROUP_SIZE),
        key=lambda group: (-group[1] / group[2], -group[2], group[0]),
    )
    for label, left, total in ranked[:5]:
        print(f"  {label} — {left / total:.1%} ({left:,} of {total:,} left)")


def report_loyal(table, customers, columns):
    stayed = ezr.clone(table, [row for row in customers if row[columns["churn"]] == "No"])
    print("\nWhat does a typical customer who stayed look like?")
    print(f"Here, 'loyal' means the customer stayed in this snapshot ({len(stayed.rows):,} customers).")
    tenures = [row[columns["tenure"]] for row in stayed.rows if row[columns["tenure"]] != "?"]
    if tenures:
        print(f"  Median tenure — {median(tenures):g} months")
    print("  Most common contract and service choices among customers who stayed")
    for name, label in {"contract": "Contract", **SERVICES}.items():
        col = stayed.cols[columns[name]]
        if col.n:
            value = ezr.mid(col)
            print(f"    {label} — {readable(value)} ({col.has[value] / col.n:.1%})")
    print("  Each percentage is for that choice on its own, among customers with a recorded answer.")


def main():
    table, columns = load_customers()
    customers = [row for row in table.rows if row[columns["churn"]] in ("Yes", "No")]
    report_churn(customers, columns)
    report_loyal(table, customers, columns)


if __name__ == "__main__":
    main()
