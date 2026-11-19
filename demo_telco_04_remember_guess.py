"""Find high-bill retention priorities and estimate churn for an example signup."""

from pathlib import Path

import ezr
from demo_marketing_02_guess import neighbor_matches
from demo_telco_03_remember import churn_rates


CONTRACTS = {
    "Month_to_month": "Month-to-month contract",
    "One_year": "One-year contract",
    "Two_year": "Two-year contract",
}
EXAMPLE_SIGNUP = {
    "contract": "Month_to_month",
    "internetService": "Fiber_optic",
    "techSupport": "No",
    "onlineSecurity": "No",
    "MonthlyCharges-": 90,
}


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    customer_id, monthly, contract, churn, tenure = map(
        names.index, ("customerID", "MonthlyCharges-", "contract", "churn", "tenure")
    )
    known = [row for row in source if row[churn] in ("Yes", "No")]

    print("Which high-paying customers should John contact first?")
    billed = [row for row in known if isinstance(row[monthly], (int, float))]
    charges = sorted(row[monthly] for row in billed)
    cutoff = charges[3 * len(charges) // 4]
    high_bill = [row for row in billed if row[monthly] >= cutoff]
    print(f"Among customers paying ${cutoff:,.2f} or more per month "
          "(roughly the top quarter), here is the share who left by contract type.")
    rates = churn_rates(high_bill, contract, churn, CONTRACTS)
    highest = max(rates.values())
    candidates = sorted(
        (row for row in high_bill
         if row[churn] == "No" and rates.get(row[contract]) == highest),
        key=lambda row: (-row[monthly], row[customer_id]),
    )
    print("Start with these five highest bills among customers who were still with "
          "the company in the highest-churn contract group. Risk is based on the group.")
    for row in candidates[:5]:
        print(f"- {row[customer_id]} pays ${row[monthly]:,.2f} per month "
              f"on a {CONTRACTS[row[contract]].lower()}.")

    print("\nHow likely is a new signup to leave in the next year?")
    print("Example signup assumed for this demo. Month-to-month fiber internet "
          "at $90 per month, with no tech support or online security.")
    signup = [EXAMPLE_SIGNUP.get(name, "?") for name in names]
    early_customers = [
        (number, row) for number, row in enumerate(known, start=1)
        if row[tenure] != "?" and row[tenure] <= 12
    ]
    _, _, neighbors = next(neighbor_matches(
        names, early_customers, [(0, signup)], EXAMPLE_SIGNUP, "churn"
    ))
    left = sum(row[churn] == "Yes" for _, row in neighbors)
    print(f"Of the {len(neighbors)} closest customer profiles with up to 12 months "
          f"of tenure, {left} had left ({left / len(neighbors):.0%}).")
    print("That gives John a snapshot-based risk signal. A reliable next-year "
          "probability requires tracking a group of new signups for 12 months.")


if __name__ == "__main__":
    main()
