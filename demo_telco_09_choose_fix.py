"""Compare a 10% monthly discount and a free additional phone line."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_04_remember_guess import BILL
from demo_telco_05_blame import churn_model
from demo_telco_07_blame import difference, rate

DEMOGRAPHICS = {
    "SeniorCitizen": {0: "non-seniors", 1: "seniors"},
    "gender": {"Female": "women", "Male": "men"},
    "partner": {"No": "customers without a partner", "Yes": "customers with a partner"},
    "dependents": {"No": "customers without dependents", "Yes": "customers with dependents"},
}


def show_discount(model, features):
    discount = features[BILL] * 0.10
    before = model.predict_proba(features)[:, 1]
    after = model.predict_proba(features.assign(**{BILL: features[BILL] - discount}))[:, 1]
    impact = features.assign(cost=discount, reduction=before - after)
    options = []
    for field, labels in DEMOGRAPHICS.items():
        for value, group in impact.groupby(field):
            if value in labels:
                cost = group["cost"].sum()
                retained = group["reduction"].sum()
                options.append((1_000 * retained / cost, labels[value], len(group),
                                retained, cost))

    efficiency, label, count, retained, cost = max(options)
    print("1. Who should get the 10% monthly discount?")
    print("   With a limited budget, we compared age, gender, partner and dependent groups "
          "by estimated departures avoided per $1,000 in monthly discounts.")
    if efficiency > 0:
        print(f"   Start with {label}. The model estimates {efficiency:.2f} fewer departures "
              "per $1,000 in monthly discounts.")
    else:
        print(f"   The model estimates no churn reduction in any group. Its highest-ranked "
              f"group was {label}.")
    print(f"   Covering all {count:,} customers in that group would cost "
          f"${cost:,.0f} per month.")
    direction = "fewer" if retained >= 0 else "more"
    print(f"   The model projects about {abs(retained):.1f} {direction} departures "
          "over the period covered by the churn records.")


def show_free_line(model, features):
    seniors = features.loc[features["SeniorCitizen"].eq(1)]
    eligible = seniors["phoneService"].eq("Yes") & seniors["multipleLines"].eq("No")
    single_line = seniors.loc[eligible]
    before = rate(model, single_line, single_line[BILL])
    after = rate(model, single_line, single_line[BILL], multipleLines="Yes")
    print("\n2. What would a free additional phone line do for seniors?")
    print(f"   For the {len(single_line):,} seniors with exactly one phone line, keeping "
          f"the bill the same puts estimated churn at {after:.1f}%, compared with "
          f"{before:.1f}% today. That's {difference(after, before)}.")
    senior_before = rate(model, seniors, seniors[BILL])
    senior_after = senior_before + (after - before) * eligible.mean()
    print(f"   Across all {len(seniors):,} seniors, offering it to that eligible group "
          f"would move estimated churn from {senior_before:.1f}% to {senior_after:.1f}% "
          f"({difference(senior_after, senior_before)}). This assumes everyone eligible accepts.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    features = customers.drop(columns=["churn", "customerID", "csv_line", "TotalCharges-"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    for field in [BILL, "SeniorCitizen", "tenure"]:
        features[field] = pd.to_numeric(features[field], errors="coerce")
    features = features.loc[features[BILL].gt(0)]
    model = churn_model(features).fit(features, customers.loc[features.index, "churn"].eq("Yes"))
    show_discount(model, features)
    show_free_line(model, features)
    print("\nThese projections use historical bills, services and churn. The records "
          "contain no results from either offer, so actual churn changes are unknown.")


if __name__ == "__main__":
    main()
