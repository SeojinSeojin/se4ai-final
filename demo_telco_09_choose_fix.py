"""Estimate two retention scenarios from the Telco churn snapshot."""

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
PRICE = "MonthlyCharges-"
DISCOUNT = 0.10


def load_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?", ""], keep_default_na=False)
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].reset_index(drop=True)
    # Customer IDs identify records. Cumulative charges mix tenure and past prices.
    features = customers.drop(columns=["customerID", "churn", "TotalCharges-"])
    features = features.loc[:, ~features.columns.str.endswith("X")].copy()
    for column in features:
        if column[0].isupper():
            features[column] = pd.to_numeric(features[column], errors="coerce")
    return features, customers["churn"].eq("Yes").astype(int)


def model_for(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name not in numeric]
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    return make_pipeline(preprocessing, LogisticRegression(max_iter=1000))


def scenario_predictions(features, churn, eligible_for_line):
    discounted = features.copy()
    discounted[PRICE] *= 1 - DISCOUNT
    free_line = features.copy()
    free_line.loc[eligible_for_line, "multipleLines"] = "Yes"

    scenarios = [features, discounted, free_line]
    predictions = np.empty((len(scenarios), len(features)))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(features, churn):
        model = model_for(features)
        model.fit(features.iloc[train], churn.iloc[train])
        for row, scenario in enumerate(scenarios):
            predictions[row, test] = model.predict_proba(scenario.iloc[test])[:, 1]
    return predictions


def report_discount(features, baseline, discounted):
    demographics = [
        ("gender", "Female", "women"),
        ("gender", "Male", "men"),
        ("SeniorCitizen", 1, "senior citizens"),
        ("SeniorCitizen", 0, "non-seniors"),
        ("partner", "Yes", "customers with a partner"),
        ("partner", "No", "customers without a partner"),
        ("dependents", "Yes", "customers with dependents"),
        ("dependents", "No", "customers without dependents"),
    ]
    results = []
    for column, value, label in demographics:
        members = features[column].eq(value) & features[PRICE].notna()
        cost = (DISCOUNT * features.loc[members, PRICE]).sum()
        if cost > 0:
            retained = (baseline[members] - discounted[members]).sum()
            results.append((retained / cost * 1_000, label, members.sum(), cost, retained))

    results.sort(reverse=True)
    print("\n1. Who should get the 10% monthly discount?")
    print("I compared one demographic at a time and ranked them by projected cancellations")
    print("avoided per $1,000 of monthly discounts. Groups can overlap.")
    print(f"{'Demographic':<31} {'Customers':>10} {'Monthly cost':>14} "
          f"{'Avoided':>9} {'Per $1,000':>11}")
    for efficiency, label, count, cost, retained in results:
        print(f"{label:<31} {count:>10,} {cost:>14,.2f} {retained:>9.1f} {efficiency:>11.2f}")

    efficiency, label, count, cost, retained = results[0]
    if efficiency > 0:
        print(f"Start with {label}. Across {count:,} customers, the model projects")
        print(f"about {retained:.1f} fewer cancellations at ${cost:,.2f} in discounts each month.")
    else:
        print("The model projects no retention gain for any of the groups tested.")


def report_free_line(seniors, eligible, churn, baseline, free_line):
    print("\n2. What if seniors get a free additional phone line?")
    print(f"{eligible.sum():,} of {seniors.sum():,} seniors already have phone service and")
    print("one line. The scenario gives each of them a second line at their current bill.")
    for label, group in [("Eligible seniors", eligible), ("All seniors", seniors)]:
        before, after = baseline[group].mean(), free_line[group].mean()
        change = 100 * (after - before)
        print(f"{label}: {before:.1%} modeled churn today, {after:.1%} with the offer "
              f"({change:+.2f} percentage points).")
    print(f"Observed churn among all seniors in the dataset was {churn[seniors].mean():.1%}.")


def main():
    features, churn = load_customers()
    seniors = features["SeniorCitizen"].eq(1)
    eligible = seniors & features["phoneService"].eq("Yes") & features["multipleLines"].eq("No")
    baseline, discounted, free_line = scenario_predictions(features, churn, eligible)

    print(f"Retention scenarios for John, based on {len(churn):,} customer records")
    report_discount(features, baseline, discounted)
    report_free_line(seniors, eligible, churn, baseline, free_line)

    print("\nHow to read these estimates")
    print("The data records customer bills and services but has no results from either offer.")
    print("The projections use relationships in the historical data as stand-ins for offer")
    print("effects and assume everyone eligible accepts. Actual lift needs a randomized pilot.")
    print("Cancellation estimates use the churn outcome recorded in the data. Only discount")
    print("costs are explicitly monthly. The ranking excludes customer lifetime value.")
    print(f"On held-out customers, the churn model had an ROC AUC of {roc_auc_score(churn, baseline):.3f}.")


if __name__ == "__main__":
    main()
