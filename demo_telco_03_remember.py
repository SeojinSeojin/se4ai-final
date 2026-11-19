"""Summarize observed customer churn for two promotion-planning questions."""

from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOW_MONTHLY_BILL = 25
LOW_CHURN_RATE = 0.01
MIN_GROUP_SIZE = 100


def churn_rate(summary):
    return summary.has.get("Yes", 0) / summary.n


def describe(summary):
    return (
        f"{summary.has.get('Yes', 0):,} of {summary.n:,} left "
        f"({churn_rate(summary):.1%})"
    )


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt: col.at for col in table.cols.values()}
    by_lines = {label: ezr.Sym() for label in ("No", "Yes", "No_phone_service")}
    low_bill_groups = {}

    for row in table.rows:
        churn = row[columns["churn"]]
        if churn not in ("Yes", "No"):
            continue

        lines = row[columns["multipleLines"]]
        if lines in by_lines:
            ezr.add(by_lines[lines], churn)

        bill = row[columns["MonthlyCharges-"]]
        contract = row[columns["contract"]]
        internet = row[columns["internetService"]]
        if bill != "?" and bill <= LOW_MONTHLY_BILL and "?" not in (contract, internet):
            ezr.add(low_bill_groups.setdefault((contract, internet), ezr.Sym()), churn)

    print("Are customers with more phone lines less likely to leave?")
    one_line, multiple_lines = by_lines["No"], by_lines["Yes"]
    difference = churn_rate(multiple_lines) - churn_rate(one_line)
    if difference > 0:
        print(f"No. Customers with multiple lines left {difference * 100:.1f} "
              "percentage points more often than customers with one line.")
    elif difference < 0:
        print(f"Yes. Customers with multiple lines left {-difference * 100:.1f} "
              "percentage points less often than customers with one line.")
    else:
        print("Both groups left at the same rate.")

    for label, key in (
        ("One phone line", "No"),
        ("Multiple phone lines", "Yes"),
        ("No phone service (shown separately)", "No_phone_service"),
    ):
        if by_lines[key].n:
            print(f"  {label} — {describe(by_lines[key])}")
    print("These are observed rates. Other differences between the groups may affect churn.")

    print("\nWhich customers are the lowest priority for retention promotions?")
    print(f"We compared customers paying ${LOW_MONTHLY_BILL:.0f} a month or less, "
          "grouped by contract and internet service.")
    print(f"A group qualifies if at least {MIN_GROUP_SIZE} customers had a known outcome "
          f"and at most {LOW_CHURN_RATE:.0%} left.")
    qualifying = [
        (contract, internet, summary)
        for (contract, internet), summary in low_bill_groups.items()
        if summary.n >= MIN_GROUP_SIZE and churn_rate(summary) <= LOW_CHURN_RATE
    ]
    for contract, internet, summary in sorted(qualifying, key=lambda group: churn_rate(group[2])):
        contract_label = contract.replace("_", "-").lower()
        internet_label = "no internet service" if internet == "No" else f"{internet} internet"
        print(f"  {contract_label.capitalize()} contracts with {internet_label} — "
              f"{describe(summary)}")
    if not qualifying:
        print("No group meets both cutoffs.")
    print(f"Across all customers with a known outcome, {describe(table.cols[columns['churn']])}.")


if __name__ == "__main__":
    main()
