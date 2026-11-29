"""Compare two retention offers using the historical Telco churn snapshot."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PRICE = "MonthlyCharges"
DISCOUNT = 0.10


def load_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    customers.columns = customers.columns.str.rstrip("+-")
    for column in customers.columns:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column], errors="coerce")
    customers = customers.dropna(subset=["churn", PRICE])
    churn = customers["churn"].map({"No": 0, "Yes": 1})
    # ID has no predictive meaning. Total charges include past bills, so they
    # are omitted to avoid having historical spending stand in for current price.
    features = customers.drop(columns=["customerID", "TotalCharges", "churn"])
    return features, churn


def estimate_offers(features, churn, eligible):
    numeric = [column for column in features if column[0].isupper()]
    symbolic = [column for column in features if column not in numeric]
    preparation = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(preparation, LogisticRegression(max_iter=1000))
    discounted = features.assign(**{PRICE: features[PRICE] * (1 - DISCOUNT)})
    extra_line = features.copy()
    extra_line.loc[eligible, "multipleLines"] = "Yes"

    # Each customer is scored by a model fit to other customers, with the
    # same fitted model used for their current and proposed service.
    predictions = np.empty((len(features), 3))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(features, churn):
        model.fit(features.iloc[train], churn.iloc[train])
        for column, scenario in enumerate((features, discounted, extra_line)):
            predictions[test, column] = model.predict_proba(scenario.iloc[test])[:, 1]
    return pd.DataFrame(
        predictions, index=features.index, columns=["current", "discount", "extra_line"]
    )


def report_discount(features, predictions):
    results = features[["SeniorCitizen", "gender", PRICE]].copy()
    results["fewer"] = predictions["current"] - predictions["discount"]
    results["cost"] = features[PRICE] * DISCOUNT
    groups = results.groupby(["SeniorCitizen", "gender"]).agg(
        customers=(PRICE, "size"), fewer=("fewer", "sum"), cost=("cost", "sum")
    ).sort_values("fewer", ascending=False)

    def label(group):
        senior, gender = group
        return f"{gender}, {'senior' if senior == 1 else 'non-senior'}"

    print("\n1. Who should get the 10% monthly discount?")
    best = groups.iloc[0]
    if best["fewer"] > 0:
        print(f"Choose {label(best.name)} customers if the goal is to prevent the most "
              "cancellations with one group-wide offer.")
    else:
        print("The model projects no reduction in cancellations for any of the four groups.")
    print("Age and gender define four groups. Costs assume every customer in the chosen group "
          "receives the discount, at current billing levels.")
    for group, row in groups.iterrows():
        change = f"{abs(row['fewer']):.1f} {'fewer' if row['fewer'] >= 0 else 'more'}"
        print(f"  {label(group)} ({row['customers']:,.0f} customers) | "
              f"{change} projected cancellations | ${row['cost']:,.0f}/month in discounts")
    positive = groups.loc[groups["fewer"] > 0]
    if not positive.empty:
        cost_per_fewer = positive["cost"] / positive["fewer"]
        efficient = cost_per_fewer.idxmin()
        print(f"On discount cost per projected cancellation avoided, {label(efficient)} "
              f"ranks first (${cost_per_fewer.loc[efficient]:,.0f} in one month's discounts "
              "per projected cancellation avoided).")


def report_extra_line(predictions, seniors, eligible):
    current = predictions.loc[seniors, "current"].mean()
    offered = predictions.loc[seniors, "extra_line"].mean()
    eligible_current = predictions.loc[eligible, "current"].mean()
    eligible_offered = predictions.loc[eligible, "extra_line"].mean()
    change = current - offered
    direction = "improves" if change >= 0 else "worsens"
    print("\n2. What would a free additional phone line do for senior churn?")
    print(f"Across all {seniors.sum():,} seniors, projected churn {direction} by "
          f"{100 * abs(change):.2f} percentage points, from {current:.2%} to {offered:.2%}.")
    print(f"Among the {eligible.sum():,} seniors with phone service and exactly one line, "
          f"projected churn goes from {eligible_current:.2%} to {eligible_offered:.2%}.")
    print("This assumes every eligible senior takes the second line, their bill stays the same, "
          "and everyone else's service stays the same.")


def main():
    features, churn = load_customers()
    seniors = features["SeniorCitizen"].eq(1)
    eligible = seniors & features["phoneService"].eq("Yes") & features["multipleLines"].eq("No")
    predictions = estimate_offers(features, churn, eligible)
    report_discount(features, predictions)
    report_extra_line(predictions, seniors, eligible)
    auc = roc_auc_score(churn, predictions["current"])
    print(f"\nThe model scored {auc:.2f} out of 1.00 on its ability to rank historical churn "
          "risk for customers it was tested on.")
    print("The estimates use historical bills and service choices as proxies for the offers. "
          "The data contain no randomized offers, and discounted prices can fall outside the "
          "amounts historically paid for similar service. A randomized pilot would measure "
          "actual take-up and churn impact before a wider rollout.")


if __name__ == "__main__":
    main()
