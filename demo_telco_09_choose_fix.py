"""Estimate two retention scenarios from the MOOT Telco churn snapshot."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
DEMOGRAPHICS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {0: "Non-seniors", 1: "Seniors"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def load_data():
    data = pd.read_csv(DATA, na_values=["?"], skipinitialspace=True)
    # ID and cumulative charges are unsuitable predictors for these scenarios.
    features = data.drop(columns=["customerID", "TotalCharges-", "churn"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    numeric = [name for name in features if name[0].isupper()]
    for name in numeric:
        features[name] = pd.to_numeric(features[name], errors="coerce")
    known = data["churn"].isin(["Yes", "No"]) & features[BILL].gt(0)
    return features.loc[known].reset_index(drop=True), data.loc[known, "churn"].eq("Yes").to_numpy()


def model_inputs(customers):
    # Senior status is coded numerically but serves as a binary indicator.
    return customers.assign(
        SeniorCitizen=customers["SeniorCitizen"].fillna(-1),
        **{
            name: customers[name].fillna("Missing").astype(str)
            for name in customers if name[0].islower()
        },
    )


def churn_model(customers):
    numeric = [name for name in customers if name[0].isupper()]
    symbolic = [name for name in customers if name[0].islower()]
    return make_pipeline(
        ColumnTransformer([
            ("numbers", StandardScaler(), numeric),
            ("categories", OneHotEncoder(handle_unknown="ignore"), symbolic),
        ]),
        LogisticRegression(solver="liblinear", max_iter=1000),
    )


def main():
    customers, churn = load_data()
    groups = [
        (label, customers[column].eq(value).to_numpy())
        for column, labels in DEMOGRAPHICS.items()
        for value, label in labels.items()
    ]
    seniors = customers["SeniorCitizen"].eq(1).to_numpy()
    eligible = seniors & customers["phoneService"].eq("Yes").to_numpy()
    eligible &= customers["multipleLines"].eq("No").to_numpy()

    current = model_inputs(customers)
    discount = customers[BILL] * 0.10
    discounted = current.assign(**{BILL: customers[BILL] - discount})
    free_line = current.loc[eligible].assign(multipleLines="Yes")
    scenarios = pd.concat([current, discounted, free_line], ignore_index=True)
    size = len(current)
    costs = np.array([discount[mask].sum() for _, mask in groups])

    def estimate(rows):
        model = churn_model(current).fit(current.iloc[rows], churn[rows])
        probabilities = model.predict_proba(scenarios)[:, 1]
        before, after_discount, after_line = np.split(probabilities, [size, 2 * size])
        retained = before - after_discount
        savings = np.array([retained[mask].sum() for _, mask in groups])
        line_reduction = before[eligible] - after_line
        return savings, before, after_discount, line_reduction

    savings, before, after_discount, line_reduction = estimate(np.arange(size))
    efficiency = savings / costs * 1000
    winner = int(np.argmax(efficiency))
    rng = np.random.default_rng(42)
    bootstrap = []
    for _ in range(200):
        saved, _, _, line = estimate(rng.integers(size, size=size))
        bootstrap.append([*(saved / costs * 1000), line.mean() * 100])
    low, high = np.percentile(bootstrap, [2.5, 97.5], axis=0)

    print("1. Who should get the 10% monthly discount?")
    label, target = groups[winner]
    if efficiency[winner] > 0:
        print(f"Test the discount first with {label.lower()}.")
    else:
        print("Hold off on a rollout. Every group has a negative point estimate, "
              "and every uncertainty range includes zero.")
        print(f"If you test one group, start with {label.lower()}, who rank first on the budget metric.")
    print(f"Offering it to all {target.sum():,} customers in that group costs "
          f"${costs[winner]:,.0f} per month in discounts at current bills.")
    print(f"The model puts their churn at {before[target].mean():.1%} before and "
          f"{after_discount[target].mean():.1%} with the discount "
          f"({savings[winner]:+.1f} expected customers retained over the dataset's churn window).")
    print("With a limited budget, groups are ranked by expected customers retained "
          "per $1,000 in monthly discounts. The groups can overlap.")
    for index in np.argsort(-efficiency):
        name, mask = groups[index]
        print(f"  {name} ({mask.sum():,})  {efficiency[index]:+.2f} "
              f"(95% bootstrap range {low[index]:+.2f} to {high[index]:+.2f})")

    print("\n2. How would a free second line affect senior churn?")
    percentage_points = line_reduction.mean() * 100
    print(f"Among the {eligible.sum():,} seniors who have exactly one phone line, "
          f"modeled churn goes from {before[eligible].mean():.1%} to "
          f"{before[eligible].mean() - line_reduction.mean():.1%} if all accept.")
    print(f"That's a change of {-percentage_points:+.2f} percentage points "
          f"(95% bootstrap range {-high[-1]:+.2f} to {-low[-1]:+.2f} points).")
    print(f"Across all {seniors.sum():,} seniors, churn goes from {before[seniors].mean():.1%} "
          f"to {before[seniors].mean() - line_reduction.sum() / seniors.sum():.1%} "
          "when the offer reaches only eligible seniors.")
    print("\nThese are scenarios based on historical customer differences. The model "
          "holds recorded plan and customer details fixed, cuts the bill for the "
          "discount, and holds the bill steady for the free line. The data contain "
          "no record of either offer. The ranges reflect sampling uncertainty. "
          "Customer self-selection and unmeasured differences can still bias the estimates. "
          "Use a randomized offer pilot to measure actual churn and take-up.")


if __name__ == "__main__":
    main()
