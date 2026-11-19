"""Compare two retention offers using historical customer profiles."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_07_blame import BILL, SERVICES, STREAMING, describe_gap, fitted_model

DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def choose_discount(features, left):
    # As in the earlier bill comparison, learn from price differences within a bundle.
    bills = features.groupby(SERVICES + STREAMING)[BILL]
    centered = features.assign(MonthlyCharges=features[BILL] - bills.transform("mean"))
    model = fitted_model(centered, left)
    current = centered.loc[~left]
    cost = features.loc[current.index, BILL] * 0.10
    discounted = current.assign(MonthlyCharges=current[BILL] - cost)
    saved = model.predict_proba(current)[:, 1] - model.predict_proba(discounted)[:, 1]
    results = current.assign(
        saved=saved, cost=cost,
        below_range=features.loc[current.index, BILL] - cost < bills.transform("min").loc[current.index],
    )
    groups = []
    for column, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = results.loc[results[column].eq(value)]
            if not group.empty:
                groups.append((label, len(group), group.saved.sum(), group.cost.sum(),
                               group.below_range.mean()))
    groups.sort(key=lambda group: group[2] / group[3], reverse=True)
    print("Who should get the 10% monthly discount?")
    winner = groups[0][0].lower()
    if groups[0][2] > 0:
        print(f"Test the discount with {winner} first. They rank first for estimated "
              "churn reduction per dollar of monthly discount.")
    else:
        print("Hold off on a rollout. The model projects higher churn in every group. "
              f"If you test one group, {winner} have the smallest projected increase "
              "per dollar of monthly discount.")
    print("Each group assumes the discount goes to all its customers recorded as staying. "
          "Groups can overlap, and the figures compare one group at a time.")
    for label, count, saved, cost, _ in groups:
        direction = "fewer" if saved >= 0 else "more"
        print(f"- {label} ({count:,}) — {abs(saved):.1f} {direction} expected departures, "
              f"${cost:,.0f} in monthly discounts, {1000 * abs(saved) / cost:.2f} "
              f"{direction} departures per $1,000 of monthly discount.")
    print(f"For {groups[0][4]:.0%} of the first-ranked group, the discounted bill falls below "
          "any bill observed for the same service bundle, so the model extends past the "
          "prices seen in the records.")


def estimate_free_line(features, left):
    seniors = features.loc[features["SeniorCitizen"].eq(1) & features["phoneService"].eq("Yes")]
    eligible = seniors.loc[~left & seniors["multipleLines"].eq("No")]
    model = fitted_model(seniors.drop(columns="SeniorCitizen"), left.loc[seniors.index])
    profiles = eligible.drop(columns="SeniorCitizen")
    before, after = [
        model.predict_proba(profiles.assign(multipleLines=lines))[:, 1].mean()
        for lines in ("No", "Yes")
    ]
    print("\nHow much could a free second phone line change senior churn?")
    print(f"For {len(eligible):,} seniors recorded as staying who have one phone line, "
          f"estimated churn goes from {describe_gap(before, after)} when we add a second "
          "line and keep their bill, contract and other recorded details fixed.")
    print("That estimate reflects how seniors with one line and seniors with multiple "
          "lines differed in the past.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    numeric = ["SeniorCitizen", "tenure", BILL]
    customers[numeric] = customers[numeric].apply(pd.to_numeric, errors="coerce")
    customers = customers.dropna(subset=[BILL, *SERVICES, *STREAMING])
    features = customers.drop(columns=["customerID", "churn", "TotalCharges"])
    left = customers["churn"].eq("Yes")
    choose_discount(features, left)
    estimate_free_line(features, left)
    print("\nThe records contain neither offer. These estimates use churn as recorded in "
          "the file, which gives no time window. A trial with a comparison group would "
          "measure how customers respond to either offer.")


if __name__ == "__main__":
    main()
