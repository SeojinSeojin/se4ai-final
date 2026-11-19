"""Estimate churn under two proposed retention offers."""

import pandas as pd

from demo_telco_01_remember import DATA
from demo_telco_02_remember import MONTHLY
from demo_telco_05_blame import fit_churn
from demo_telco_07_blame import BASE_SERVICES, BUNDLE, CONTROLS, PRICE_GAP, STREAMING


DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"No": "Customers without a partner", "Yes": "Customers with a partner"},
    "dependents": {"No": "Customers without dependents", "Yes": "Customers with dependents"},
}


def show_discount(customers):
    discount = 0.10
    customers = customers.assign(**{BUNDLE: customers[BASE_SERVICES + STREAMING]
                                    .agg("|".join, axis=1)})
    prices = customers.groupby(BUNDLE)[MONTHLY]
    customers[PRICE_GAP] = customers[MONTHLY] - prices.transform("mean")
    features = CONTROLS + [BUNDLE, PRICE_GAP]
    model = fit_churn(customers, features)
    current = customers[features]
    cost = discount * customers[MONTHLY]
    discounted = current.assign(**{PRICE_GAP: current[PRICE_GAP] - cost})
    saved = model.predict_proba(current)[:, 1] - model.predict_proba(discounted)[:, 1]
    below_range = (customers[MONTHLY] - cost).lt(prices.transform("min"))

    results = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = customers[field].eq(value)
            savings, monthly_cost = saved[group].sum(), cost[group].sum()
            results.append((1000 * savings / monthly_cost, label, group.sum(),
                            savings, monthly_cost, below_range[group].mean()))

    print("1. Who should get the 10% monthly discount?")
    print("I ranked eight demographic groups by estimated departures avoided per "
          "$1,000 of monthly discounts, assuming everyone in the group gets the discount.")
    ranked = sorted(results, reverse=True)
    for efficiency, label, count, savings, monthly_cost, below in ranked:
        print(f"  {label} ({count:,}) — {efficiency:+.2f} per $1,000, "
              f"{savings:+.1f} estimated departures avoided, "
              f"${monthly_cost:,.0f}/month, {below:.0%} below observed bundle prices.")
    efficiency, label, *_ = ranked[0]
    if efficiency > 0:
        print(f"First group to test — {label.lower()}.")
    else:
        print("Hold off on a rollout. The model projects no churn reduction for any "
              f"group. {label} had the highest score.")
    print("The model compares prices within service bundles. A discounted bill "
          "below the observed bundle range requires extrapolation.")


def show_senior_line(customers):
    seniors = customers.loc[customers["SeniorCitizen"].eq(1)]
    subscribers = seniors.loc[seniors["phoneService"].eq("Yes")
                              & seniors["multipleLines"].isin(["Yes", "No"])]
    eligible = subscribers.loc[subscribers["multipleLines"].eq("No")]
    features = [column for column in CONTROLS + BASE_SERVICES + STREAMING + [MONTHLY]
                if column not in {"SeniorCitizen", "phoneService"}]
    model = fit_churn(subscribers, features)
    current = eligible[features]
    before = model.predict_proba(current)[:, 1].mean()
    after = model.predict_proba(current.assign(multipleLines="Yes"))[:, 1].mean()
    change = 100 * (after - before)
    overall_before = seniors["left"].mean()
    overall_after = overall_before + (after - before) * len(eligible) / len(seniors)

    print("\n2. How would a free second phone line affect senior churn?")
    print(f"  For the {len(eligible):,} seniors with one line, estimated churn goes "
          f"from {before:.1%} to {after:.1%} ({change:+.2f} percentage points) "
          "if all of them add a line and their bills stay the same.")
    print(f"  Across all {len(seniors):,} seniors, applying that change to the observed "
          f"churn rate gives {overall_after:.1%}, from {overall_before:.1%} "
          f"({100 * (overall_after - overall_before):+.2f} percentage points).")


def main():
    customers = pd.read_csv(DATA, na_values=["?", " "])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    show_discount(customers.dropna(subset=BASE_SERVICES + STREAMING + [MONTHLY]))
    show_senior_line(customers)
    print("\nBoth estimates use historical customer differences. A randomized offer "
          "test would measure the actual churn effect and take-up.")


if __name__ == "__main__":
    main()
