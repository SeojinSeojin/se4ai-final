"""Find high-paying accounts at risk and score an illustrative new account."""

from itertools import chain
from pathlib import Path
from random import Random
from statistics import quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SHORTLIST_SIZE = 10
MIN_GROUP_SIZE = 75


def load_customers():
    source = ezr.csv(str(DATA))
    names = next(source)
    account = names.index("customerID")
    monthly = names.index("MonthlyCharges-")
    total = names.index("TotalCharges-")
    churn = names.index("churn")

    # Use historical churn as the sole tree target. Monthly charges are
    # available at scoring time, and cumulative charges are omitted.
    columns = names.copy()
    columns[account] = "customerIDX"
    columns[monthly] = "MonthlyCharges"
    columns[total] = "TotalChargesX"
    columns[churn] = "Churn+"
    columns[names.index("tenure")] = "Tenure"  # Months, as an ordered input.

    customers = []
    for row in source:
        if row[churn] in ("Yes", "No"):
            row = ["?" if value == "" else value for value in row]
            row[churn] = int(row[churn] == "Yes")
            customers.append(row)
    return columns, customers, account, monthly, churn


def train(columns, customers):
    table = ezr.Tbl(chain([columns], customers))
    return ezr.tree(table, table.rows)


def group_outcomes(model, customer, churn):
    group = ezr.leaf(model, customer).rows
    return sum(row[churn] for row in group), len(group)


def main():
    columns, customers, account, monthly, churn = load_customers()
    ezr.the.Leaf = MIN_GROUP_SIZE
    cutoff = quantiles([row[monthly] for row in customers if row[monthly] != "?"], n=4)[2]
    Random(42).shuffle(customers)
    halves = (customers[::2], customers[1::2])
    models = [train(columns, half) for half in halves]

    shortlist = []
    for model, scoring_rows in zip(models, reversed(halves)):
        for row in scoring_rows:
            if row[churn] == 0 and row[monthly] != "?" and row[monthly] >= cutoff:
                left, count = group_outcomes(model, row, churn)
                risk = left / count
                shortlist.append((risk * row[monthly], risk, row[monthly], row[account]))
    shortlist.sort(reverse=True)

    print("Which high-paying customers should we contact first?")
    print(f"These accounts were still with us in the data and paid at least "
          f"${cutoff:,.2f} per month (the top quarter).")
    print("For each account, estimated risk is the share who left in a group of "
          "similar accounts learned from other customers.")
    print("The list ranks accounts by their monthly bill multiplied by that risk.")
    print(f"{'Customer ID':<16} {'Monthly bill':>13} {'Estimated risk':>15} {'Bill × risk':>13}")
    for exposure, risk, bill, customer_id in shortlist[:SHORTLIST_SIZE]:
        print(f"{customer_id:<16} ${bill:>12,.2f} {risk:>14.1%} ${exposure:>12,.2f}")

    example = {
        "gender": "Female", "SeniorCitizen": 0, "partner": "No",
        "dependents": "No", "Tenure": 0, "phoneService": "Yes",
        "multipleLines": "No", "internetService": "Fiber_optic",
        "onlineSecurity": "No", "onlineBackup": "No",
        "deviceProtection": "No", "techSupport": "No",
        "streamingTV": "Yes", "streamingMovies": "No",
        "contract": "Month_to_month", "paperlessBilling": "Yes",
        "paymentMethod": "Electronic_check", "MonthlyCharges": 85.0,
    }
    new_customer = [example.get(name, "?") for name in columns]
    outcomes = [group_outcomes(model, new_customer, churn) for model in models]
    left = sum(pair[0] for pair in outcomes)
    count = sum(pair[1] for pair in outcomes)
    print("\nHow likely is a new customer to leave in the next year?")
    print("Example profile: a new signup paying $85 per month for fiber on a "
          "month-to-month contract, with no tech support.")
    print(f"About {left / count:.0%} of comparable customers in the data left "
          f"({left} of {count}).")
    print("The file has no departure dates or 12-month follow-up, so the chance "
          "of leaving within the next year cannot be estimated from it.")


if __name__ == "__main__":
    main()
