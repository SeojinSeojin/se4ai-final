"""Find retention prospects with high monthly bills and estimate new-customer churn."""

from collections import defaultdict

import ezr
from demo_marketing_02_guess import estimate
from demo_telco_03_remember import churn_rate, describe


DATA = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
SIGNUP_FIELDS = ("contract", "internetService", "onlineSecurity", "techSupport", BILL)
NEW_CUSTOMER = {
    "contract": "Month_to_month",
    "internetService": "Fiber_optic",
    "onlineSecurity": "No",
    "techSupport": "No",
    BILL: 90,
}


def high_bill_prospects(customers):
    billed = sorted(
        (row for row in customers if row[BILL] != "?"),
        key=lambda row: row[BILL],
        reverse=True,
    )
    cutoff = billed[(len(billed) - 1) // 4][BILL]
    groups = defaultdict(ezr.Sym)
    for row in billed:
        if row[BILL] >= cutoff and row["contract"] != "?":
            ezr.add(groups[row["contract"]], row["churn"])

    print("1. Which high-paying customers should John contact first?")
    print(f"Among customers in the top quarter of monthly bills "
          f"(${cutoff:,.2f} and up), these were the observed churn rates:")
    ranked = sorted(groups, key=lambda contract: churn_rate(groups[contract]), reverse=True)
    for contract in ranked:
        print(f"  {contract.replace('_', '-').capitalize()} — {describe(groups[contract])}")

    prospects = [row for row in billed if row[BILL] >= cutoff
                 and row["contract"] == ranked[0] and row["churn"] == "No"]
    print("Start with the highest bills in the highest-churn contract group. "
          "These accounts were recorded as staying:")
    for row in prospects[:5]:
        print(f"  {row['customerID']} — ${row[BILL]:,.2f} per month")


def main():
    source = ezr.csv(DATA)
    header = next(source)
    outcome = header.index("churn")
    history = [row for row in source if row[outcome] in ("Yes", "No")]
    high_bill_prospects([dict(zip(header, row)) for row in history])

    print("\n2. How likely is a new customer to leave in the next year?")
    print("Example signup (no profile was supplied) — month-to-month fiber, "
          "no online security or tech support, $90 per month.")
    customer = [NEW_CUSTOMER.get(name, "?") for name in header]
    header[outcome] = "Churned"
    for row in history:
        row[outcome] = int(row[outcome] == "Yes")
    rate, = estimate(header, history, customer, SIGNUP_FIELDS, ("Churned",))
    print(f"{rate:.0%} of the 50 most similar historical customers were recorded as leaving.")
    print("The file gives no 12-month follow-up window, so a next-year probability "
          "cannot be estimated from it. Use this comparison as a rough risk signal.")


if __name__ == "__main__":
    main()
