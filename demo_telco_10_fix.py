"""Estimate churn for John's two proposed retention offers."""

import pandas as pd

from demo_telco_01_remember import DATA
from demo_telco_02_remember import MONTHLY
from demo_telco_05_blame import fit_churn
from demo_telco_07_blame import BASE_SERVICES, CONTROLS, STREAMING

MONTH_TO_MONTH = "Month_to_month"
ONE_YEAR = "One_year"
FEATURES = ["Tenure", *[field for field in CONTROLS if field != "tenure"],
            *BASE_SERVICES, *STREAMING, MONTHLY]
INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber internet", "No": "No internet"}


def churn_scenarios(customers, eligible, field, new_value, features=FEATURES):
    model = fit_churn(customers, features)
    current = eligible[features]
    return pd.DataFrame({
        "before": model.predict_proba(current)[:, 1],
        "after": model.predict_proba(current.assign(**{field: new_value}))[:, 1],
    }, index=eligible.index)


def show_support(customers):
    first_year = customers.loc[customers["contract"].eq(MONTH_TO_MONTH)
                               & customers["Tenure"].between(0, 12)]
    internet = first_year.loc[first_year["techSupport"].isin(["Yes", "No"])]
    eligible = internet.loc[internet["techSupport"].eq("No")]
    predictions = churn_scenarios(
        internet, eligible, "techSupport", "Yes",
        [field for field in FEATURES if field != "contract"],
    )
    before, after = predictions.mean()
    print("1. Free tech support in the first year")
    print(f"  For {len(eligible):,} month-to-month internet customers who lack support, "
          f"estimated churn goes from {before:.1%} to {after:.1%}, "
          f"a drop of {100 * (before - after):.1f} percentage points "
          f"if everyone adds support and their bill stays the same.")
    overall = first_year["left"].mean()
    drop = (before - after) * len(eligible) / len(first_year)
    print(f"  Across all {len(first_year):,} first-year month-to-month customers, "
          f"that would move observed churn from {overall:.1%} to an estimated "
          f"{overall - drop:.1%}, a drop of {100 * drop:.1f} percentage points.")


def show_contract(customers):
    comparisons = customers.loc[customers["contract"].isin([MONTH_TO_MONTH, ONE_YEAR])
                                & customers["Tenure"].notna()
                                & customers["internetService"].isin(INTERNET)].copy()
    comparisons["first_year"] = comparisons["Tenure"].le(12)
    results = []
    for (internet, first_year), group in comparisons.groupby(["internetService", "first_year"]):
        eligible = group.loc[group["contract"].eq(MONTH_TO_MONTH)]
        peers = group["contract"].eq(ONE_YEAR).sum()
        features = [field for field in FEATURES if field != "internetService"]
        before, after = churn_scenarios(group, eligible, "contract", ONE_YEAR, features).mean()
        tenure = "first year" if first_year else "after the first year"
        results.append((before - after, INTERNET[internet], tenure,
                        len(eligible), peers, before, after))

    print("\n2. Who would benefit most from switching to a one-year contract?")
    print("  Ranked by estimated churn drop if customers switch. The estimates hold "
          "bills steady. The discount size and how many people would accept are unknown.")
    for drop, internet, tenure, count, peers, before, after in sorted(results, reverse=True):
        print(f"  {internet}, {tenure} — {100 * drop:+.1f} percentage points "
              f"of churn reduction ({before:.1%} to {after:.1%}, "
              f"{count:,} month-to-month customers and {peers:,} one-year comparisons).")
    print("  The first-year fiber estimate is especially uncertain because it has only "
          "a handful of one-year comparisons.")


def main():
    customers = pd.read_csv(DATA, na_values=["?", " "])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["Tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["left"] = customers["churn"].eq("Yes")
    show_support(customers)
    show_contract(customers)
    print("\nThese estimates compare similar customers in historical records. "
          "A small randomized offer test would measure actual churn changes and acceptance.")


if __name__ == "__main__":
    main()
