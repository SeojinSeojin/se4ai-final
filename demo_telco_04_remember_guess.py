"""Identify high-bill retention candidates and estimate churn for a sample sign-up."""

from collections import defaultdict

import ezr
from demo_marketing_02_guess import NEIGHBORS, model
from demo_telco_01_remember import DATA
from demo_telco_03_remember import report


CHARGES = "MonthlyCharges-"
SIGNUP = {
    "contract": "Month_to_month",
    "internetService": "Fiber_optic",
    "techSupport": "No",
    "onlineSecurity": "No",
    CHARGES: 90,
}


def retention_candidates(customers):
    print("Which customers pay the most and are most at risk of leaving?")
    billed = sorted(
        (row for row in customers if row[CHARGES] != "?"),
        key=lambda row: row[CHARGES],
        reverse=True,
    )
    if not billed:
        print("  No monthly bills were recorded.")
        return

    cutoff = billed[(len(billed) - 1) // 4][CHARGES]
    print(f"  The top quarter of monthly bills starts at ${cutoff:,.2f}, including ties.")
    contracts = defaultdict(ezr.Num)
    for row in billed:
        if row[CHARGES] >= cutoff and row["contract"] != "?":
            ezr.add(contracts[row["contract"]], row["churn"] == "Yes")

    if not contracts:
        print("  No contract types were recorded for customers in this price range.")
        return

    ranked = sorted(contracts, key=lambda term: (-ezr.mid(contracts[term]), -contracts[term].n))
    print("  Recorded churn among these customers by contract type")
    for term in ranked:
        report(term.replace("_", "-").capitalize(), contracts[term])

    candidates = [
        row for row in billed
        if row[CHARGES] >= cutoff and row["contract"] == ranked[0] and row["churn"] == "No"
    ]
    if candidates:
        print("  For a limited outreach list, start with the highest bills in the")
        print("  contract group with the highest churn, among customers recorded as staying.")
        for row in candidates[:5]:
            print(f"    {row['customerID']} — ${row[CHARGES]:,.2f}/month")
    else:
        print("  The highest-churn group has no customers recorded as staying.")


def new_customer_estimate(header, rows):
    print("\nHow likely is a new customer to leave in the next year?")
    print("  The dataset has no 12-month follow-up, so an annual probability is unavailable.")
    print("  Example sign-up: month-to-month, fiber internet, no tech support or")
    print(f"  online security, and a ${SIGNUP[CHARGES]:.2f} monthly bill.")
    if not rows:
        print("  No recorded churn outcomes are available for comparison.")
        return

    outcome = "Left+"
    # The bill is an input for this estimate, so remove its goal suffix.
    model_header = [name.removesuffix("-") if name == CHARGES else name for name in header]
    features = tuple(name.removesuffix("-") for name in SIGNUP)
    predict = model([*model_header, outcome], rows, features, (outcome,))
    chance, = predict([SIGNUP.get(name, "?") for name in header] + ["?"])
    print(f"  {chance:.0%} of the {min(NEIGHBORS, len(rows))} most similar customers "
          "were recorded as leaving.")
    print("  Use that historical share as a rough indication of churn risk.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    churn_at = header.index("churn")
    rows = [row for row in source if row[churn_at] in ("Yes", "No")]

    retention_candidates([dict(zip(header, row)) for row in rows])
    new_customer_estimate(header, [row + [int(row[churn_at] == "Yes")] for row in rows])


if __name__ == "__main__":
    main()
