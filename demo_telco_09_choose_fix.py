"""Compare two retention offers using historical churn scenarios."""

import pandas as pd
from sklearn.linear_model import LogisticRegression

from demo_telco_01_remember import TELCO_DATA, load_customers
from demo_telco_07_blame import BILL, churn_rate, fit_model


def choose_discount(model, active):
    known = active.dropna(subset=["SeniorCitizen", "partner", "dependents"])
    senior = known["SeniorCitizen"].map({1: "Seniors", 0: "Non-seniors"})
    alone = known["partner"].eq("No") & known["dependents"].eq("No")
    segment = senior + alone.map({
        True: " with neither a partner nor dependents",
        False: " with a partner or dependents",
    })
    results = []
    for name, accounts in known.groupby(segment):
        discounts = 0.10 * accounts[BILL]
        before = churn_rate(model, accounts)
        after = churn_rate(model, accounts, **{BILL: accounts[BILL] - discounts})
        fewer = (before - after) * len(accounts)
        cost = discounts.sum()
        results.append((1000 * fewer / cost, name, len(accounts), before, after, cost))

    results.sort(reverse=True)
    efficiency, name, *_ = results[0]
    print("Who should get the 10% monthly discount?")
    if efficiency > 0:
        print(f"  First group to test: {name.lower()}.")
    else:
        print("  The model gives no group a churn benefit from the discount.")
        print(f"  If a group must be selected for a test, start with {name.lower()}.")
    print("  With a limited budget, I ranked groups by modeled churn reduction per")
    print("  $1,000 of monthly discounts, assuming every account in the group gets 10% off.")
    for efficiency, name, count, before, after, cost in results:
        print(f"  {name} ({count:,} accounts)\n"
              f"    Churn {before:.2%} to {after:.2%} | ${cost:,.0f}/month in discounts | "
              f"{efficiency:+.2f} departures avoided per $1,000 (modeled)")


def estimate_free_line(features, left):
    senior = features["SeniorCitizen"].eq(1)
    phone = features["phoneService"].eq("Yes")
    known_lines = features["multipleLines"].isin(["Yes", "No"])
    examples = features.loc[senior & phone & known_lines]
    model = fit_model(examples, left.loc[examples.index], LogisticRegression(max_iter=1000))
    active_seniors = senior & ~left
    eligible = examples.loc[~left & examples["multipleLines"].eq("No")]
    before = churn_rate(model, eligible)
    after = churn_rate(model, eligible, multipleLines="Yes")
    change = after - before
    overall_change = change * len(eligible) / active_seniors.sum()

    print("\nHow would a free second phone line affect senior churn?")
    if change > 0:
        print("  In this scenario, churn rises for eligible seniors.")
    print(f"  {len(eligible):,} of {active_seniors.sum():,} seniors recorded as staying "
          "already have phone service and one line.")
    print(f"  If all eligible seniors added a line at the same monthly bill, modeled churn")
    print(f"  would go from {before:.2%} to {after:.2%}, a change of "
          f"{100 * change:+.2f} percentage points for those seniors.")
    print(f"  Across all seniors recorded as staying, that is a {100 * overall_change:+.2f}-point "
          "change if everyone else is unaffected.")


def main():
    customers = load_customers(TELCO_DATA)
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].dropna(subset=[BILL])
    features = customers.drop(columns=["customerID", "churn", "TotalCharges"]).assign(
        tenure=pd.to_numeric(customers["tenure"], errors="coerce")
    )
    left = customers["churn"].eq("Yes")
    model = fit_model(features, left, LogisticRegression(max_iter=1000))
    choose_discount(model, features.loc[~left])
    estimate_free_line(features, left)
    print("\nBoth scenarios change the offer terms in a model while keeping other recorded")
    print("  account details fixed. Churn estimates use the outcome recorded in the file.")
    print("  The file contains no results from either offer. A randomized pilot with a")
    print("  group that receives the offer and a group that does not can measure actual impact.")


if __name__ == "__main__":
    main()
