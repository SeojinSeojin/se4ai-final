"""Rank retention calls and estimate churn for an example customer."""

from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
EXAMPLE = {
    "tenure": 2,
    "contract": "Month_to_month",
    "internetService": "Fiber_optic",
    "MonthlyCharges-": 90,
    "onlineSecurity": "No",
    "techSupport": "No",
    "paymentMethod": "Electronic_check",
}


def model_row(record, fields):
    values = [record.get(field, "?") for field in fields]
    return values + [{"Yes": 1, "No": 0}.get(record.get("churn"), "?")]


def fit(header, rows):
    table = ezr.Tbl([header, *rows])
    return ezr.tree(table, table.rows)


def estimate(tree, row):
    # Stop at the last comparison group supported by the known information.
    while tree.kids and row[tree.at] != "?":
        tree = tree.kids[0 if tree.go(row) else 1]
    churned = sum(record[-1] for record in tree.rows)
    return churned / len(tree.rows), churned, len(tree.rows)


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    fields = [
        name for name in names
        if name not in {"customerID", "TotalCharges-", "churn"} and not name.endswith("X")
    ]
    # Tenure is measured in months. Monthly charges are a predictor here.
    header = [
        "Tenure" if name == "tenure" else name.rstrip("+-") for name in fields
    ] + ["Churn+"]
    records = [dict(zip(names, values)) for values in source]
    records = [record for record in records if record["churn"] in {"Yes", "No"}]
    Random(42).shuffle(records)
    rows = [model_row(record, fields) for record in records]
    baseline = sum(row[-1] for row in rows) / len(rows)

    ezr.the.Leaf = 100
    scored = []
    for fold in range(5):
        training = [row for index, row in enumerate(rows) if index % 5 != fold]
        tree = fit(header, training)
        for record, row in zip(records[fold::5], rows[fold::5]):
            risk, _, _ = estimate(tree, row)
            bill = record["MonthlyCharges-"]
            if isinstance(bill, (int, float)):
                scored.append((bill * risk, record["customerID"], bill, risk))

    bills = sorted(item[2] for item in scored)
    cutoff = bills[3 * (len(bills) - 1) // 4]
    priority = sorted(
        (item for item in scored if item[2] >= cutoff and item[3] > baseline),
        key=lambda item: (-item[0], -item[3], item[1]),
    )

    print("1. Which high-paying customers should we prioritize for retention?")
    print(f"These historical accounts paid ${cutoff:,.2f}/month or more "
          f"(roughly the top quarter) and scored above the overall churn rate ({baseline:.1%}).")
    print("Each score comes from a model trained without that account's churn outcome.")
    print("Ranked by monthly bill multiplied by estimated churn risk.")
    print(f"{'Account':<15} {'Monthly bill':>13} {'Churn risk':>11} {'Bill × risk':>13}")
    for exposure, account, bill, risk in priority[:10]:
        print(f"{account:<15} {bill:>13,.2f} {risk:>11.0%} {exposure:>13,.2f}")
    print("Check which accounts are still active before using the list for outreach.")

    risk, churned, count = estimate(fit(header, rows), model_row(EXAMPLE, fields))
    print("\n2. How likely is a new customer to leave in the next year?")
    print("Example customer assumed since no profile was supplied. "
          "Two months of service, month-to-month fiber plan, $90/month, "
          "electronic check, and no online security or tech support.")
    print(f"Estimated churn risk is {risk:.0%}. "
          f"In the model's comparison group, {churned} of {count:,} customers left.")
    print("The file records whether customers left and gives no observation dates. "
          "This estimate reflects historical churn and cannot be calibrated to a 12-month window.")


if __name__ == "__main__":
    main()
