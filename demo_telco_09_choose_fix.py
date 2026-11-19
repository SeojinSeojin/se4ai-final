"""Estimate two retention offer scenarios from the Telco churn snapshot."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PRICE = "MonthlyCharges-"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def scenario_predictions(features, churn, offered_features):
    """Predict each customer's current and offer scenarios with the same held-out model."""
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    model = make_pipeline(
        ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("symbolic", make_pipeline(
                SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
            ), symbolic),
        ]),
        LogisticRegression(max_iter=1000),
    )
    predictions = pd.DataFrame(index=features.index, columns=["current", "offer"], dtype=float)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, held_out in folds.split(features, churn):
        model.fit(features.iloc[train], churn.iloc[train])
        predictions.iloc[held_out, 0] = model.predict_proba(features.iloc[held_out])[:, 1]
        predictions.iloc[held_out, 1] = model.predict_proba(offered_features.iloc[held_out])[:, 1]
    return predictions


def discount_answer(features, churn):
    discounted = features.copy()
    discounted[PRICE] *= 1 - DISCOUNT
    predictions = scenario_predictions(features, churn, discounted)
    reduction = predictions["current"] - predictions["offer"]
    groups = []
    for column, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            eligible = features[column].eq(value) & features[PRICE].notna()
            monthly_cost = DISCOUNT * features.loc[eligible, PRICE].sum()
            if monthly_cost > 0:
                retained = reduction[eligible].sum()
                groups.append((retained / monthly_cost * 1000, retained, monthly_cost,
                               int(eligible.sum()), label))

    groups.sort(reverse=True)
    efficiency, retained, cost, count, label = groups[0]
    print("1. Who should get the 10% monthly discount?")
    print("   With a limited budget, rank groups by predicted cancellations avoided")
    print("   per $1,000 of monthly discounts. The groups overlap, so choose just one.")
    if retained > 0:
        print(f"   First choice: {label.lower()}. For {count:,} accounts, the model estimates")
        print(f"   {retained:.1f} fewer cancellations at a discount cost of ${cost:,.0f} per month")
        print(f"   ({efficiency:.2f} fewer cancellations per $1,000 of monthly discounts).")
        _, most_retained, total_cost, _, largest_group = max(groups, key=lambda group: group[1])
        if largest_group != label:
            print(f"   For the largest total reduction, {largest_group.lower()} lead with")
            print(f"   {most_retained:.1f} fewer cancellations at ${total_cost:,.0f} per month.")
    else:
        print(f"   The model projects no savings in cancellations for any group.")
        print(f"   The highest-ranked group is {label.lower()}, with a modeled change of")
        print(f"   {-retained:+.1f} cancellations at ${cost:,.0f} per month for {count:,} accounts.")

    print("   Group comparison (fewer cancellations / monthly discount cost)")
    for _, saved, monthly_cost, _, group in groups:
        print(f"   {group:30} {saved:+6.1f} / ${monthly_cost:>8,.0f}")


def free_line_answer(features, churn):
    seniors = features.loc[features["SeniorCitizen"].eq(1)]
    eligible = seniors["phoneService"].eq("Yes") & seniors["multipleLines"].eq("No")
    with_free_line = seniors.copy()
    with_free_line.loc[eligible, "multipleLines"] = "Yes"
    predictions = scenario_predictions(seniors, churn.loc[seniors.index], with_free_line)
    print("\n2. What would a free additional line do for senior churn?")
    print(f"   {eligible.sum():,} of {len(seniors):,} seniors have exactly one phone line.")
    print("   Assume all eligible seniors take the free line and keep their current bill.")
    for label, rates in [
        ("Eligible seniors", predictions.loc[eligible]),
        ("All seniors", predictions),
    ]:
        before, after = rates.mean() * 100
        print(f"   {label}: {before:.1f}% to {after:.1f}% modeled churn "
              f"({after - before:+.2f} percentage points).")


def main():
    data = pd.read_csv(DATA, na_values=["?"], skipinitialspace=True)
    data = data.loc[data["churn"].isin(["Yes", "No"])]
    churn = data["churn"].eq("Yes")
    # Account IDs identify individuals. Cumulative charges largely reflect price and tenure.
    features = data.drop(columns=["customerID", "TotalCharges-", "churn"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    discount_answer(features, churn)
    free_line_answer(features, churn)
    print("\nThese are estimates from historical billing, service and churn patterns.")
    print("The data contain no randomized offers, so the actual effects are unknown.")
    print("The cancellation estimates use the dataset's churn window. Costs are monthly.")
    print("Use a small randomized offer test to measure actual retention before rollout.")


if __name__ == "__main__":
    main()
