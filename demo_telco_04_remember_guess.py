"""Identify high-bill retention prospects and estimate churn for an example."""

from collections import defaultdict
from statistics import quantiles

import ezr
from demo_telco_01_remember import DATA, label, tenure_band
from demo_telco_03_remember import report


def churn_rate(outcome):
    return outcome.has.get("Yes", 0) / outcome.n


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    id_at, bill_at, churn_at, contract_at, tenure_at, internet_at = (
        table.names.index(name)
        for name in ("customerID", "MonthlyCharges-", "churn", "contract", "tenure",
                     "internetService")
    )
    high_bill = quantiles(row[bill_at] for row in table.rows if row[bill_at] != "?")[2]

    def profile(bill, contract, tenure, internet):
        return bill >= high_bill, contract, tenure_band(tenure), internet

    outcomes = defaultdict(ezr.Sym)
    candidates = []
    for row in table.rows:
        bill, contract, tenure, internet = (
            row[bill_at], row[contract_at], row[tenure_at], row[internet_at]
        )
        if "?" in (bill, contract, tenure, internet):
            continue
        group = profile(bill, contract, tenure, internet)
        if row[churn_at] in ("Yes", "No"):
            ezr.add(outcomes[group], row[churn_at])
        if group[0] and row[churn_at] == "No":
            candidates.append((row[id_at], bill, group))

    print("Which high-paying customers should John contact first?")
    print(f"  High-paying means a bill of at least ${high_bill:.2f}/month (the top quarter).")
    print("  Among accounts recorded as staying, these have the highest historical")
    print("  churn rates for customers with the same bill band, contract, tenure band")
    print("  and internet service. Groups need at least 25 recorded outcomes.")
    ranked = sorted(
        ((customer, bill, group) for customer, bill, group in candidates
         if outcomes[group].n >= 25),
        key=lambda item: (-churn_rate(outcomes[item[2]]), -item[1], item[0]),
    )
    for customer, bill, group in ranked[:5]:
        _, contract, tenure, internet = group
        report(f"{customer} — ${bill:.2f}/month, {label(contract)}, {tenure}, {label(internet)}",
               outcomes[group])
    if not ranked:
        print("  No accounts met those criteria.")

    print("\nHow likely is a new customer to leave in the next year?")
    print("  Example profile (no customer details were supplied): newly signed up,")
    print("  month-to-month contract, fiber optic internet, and a $95/month bill.")
    example = profile(95, "Month_to_month", 0, "Fiber_optic")
    report("Historical churn among similar customers", outcomes[example])
    print("  Use this rate as an early risk signal. The file gives no follow-up")
    print("  dates or churn window, so it cannot establish a 12-month probability.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
