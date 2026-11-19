"""Identify high-paying retention candidates and estimate a new customer's risk."""

from heapq import nsmallest
from math import ceil
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
NEIGHBORS = 100
OUTREACH_SLOTS = 10
NEW_CUSTOMER = {
    "tenure": 1,
    "contract": "Month_to_month",
    "internetService": "Fiber_optic",
    "techSupport": "No",
    "paymentMethod": "Electronic_check",
    "MonthlyCharges-": 85.0,
}


def load_customers():
    source = iter(ezr.csv(str(DATA)))
    original_names = next(source)
    names = original_names.copy()
    names[names.index("customerID")] = "customerIDX"
    names[names.index("churn")] = "churn!"
    return ezr.Tbl([names, *(row for row in source if row[-1] in ("Yes", "No"))])


def estimate(table, profile, churn_at, exclude=None):
    # Billing goals keep their MOOT roles. The current monthly bill is also
    # known at prediction time, so include it explicitly in the comparison.
    columns = [col for col in table.x if profile[col.at] != "?"]
    monthly = table.cols[table.names.index("MonthlyCharges-")]
    if profile[monthly.at] != "?":
        columns.append(monthly)

    def distance(row):
        return ezr.dist(
            (ezr.gap(col, profile[col.at], row[col.at]) for col in columns),
            len(columns),
        )

    peers = nsmallest(
        NEIGHBORS, (row for row in table.rows if row is not exclude), key=distance
    )
    departures = sum(peer[churn_at] == "Yes" for peer in peers)
    return departures, len(peers)


def main():
    table = load_customers()
    id_at = table.names.index("customerIDX")
    monthly_at = table.names.index("MonthlyCharges-")
    churn_at = table.names.index("churn!")
    active = sorted(
        (row for row in table.rows if row[churn_at] == "No" and row[monthly_at] != "?"),
        key=lambda row: row[monthly_at],
        reverse=True,
    )
    cutoff = active[ceil(len(active) / 4) - 1][monthly_at]
    candidates = []
    for row in active:
        bill = row[monthly_at]
        if bill < cutoff:
            break
        departures, count = estimate(table, row, churn_at, exclude=row)
        risk = departures / count
        candidates.append((bill * risk, bill, risk, row[id_at]))

    print("Which high-paying customers should John contact first?")
    print(f"Among customers recorded as still with us, the highest-paying quarter")
    print(f"starts at ${cutoff:.2f} a month. For {OUTREACH_SLOTS} outreach slots, start here.")
    print("Priority combines the monthly bill with how often similar customers left.")
    print(f"{'Customer ID':<16} {'Monthly bill':>12} {'Similar customers who left':>26}")
    for _, bill, risk, customer_id in sorted(candidates, reverse=True)[:OUTREACH_SLOTS]:
        print(f"{customer_id:<16} ${bill:>11.2f} {risk:>26.0%}")

    profile = [NEW_CUSTOMER.get(name, "?") for name in table.names]
    departures, count = estimate(table, profile, churn_at)
    print("\nHow likely is a new customer to leave in the next year?")
    print("Example customer: one month of tenure, month-to-month fiber plan,")
    print("no tech support, electronic check, and an $85 monthly bill.")
    print(f"{departures} of the {count} most similar customers were recorded as having")
    print(f"left ({departures / count:.0%}). Use that as a relative risk signal.")
    print("The file has no dates or 12-month follow-up, so an annual probability")
    print("cannot be estimated from these records.")


if __name__ == "__main__":
    main()
