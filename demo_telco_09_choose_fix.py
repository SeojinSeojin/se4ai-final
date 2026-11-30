"""Estimate churn under two hypothetical offers using historical customer records."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PRICE = "MonthlyCharges-"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {1: "Senior citizens", 0: "Non-seniors"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {
        "Yes": "Customers with dependents",
        "No": "Customers without dependents",
    },
}


def load_data():
    records = pd.read_csv(DATA, na_values=["?", " ", ""])
    records = records.loc[records["churn"].isin(["Yes", "No"])]
    # Customer IDs are unique. Total charges combine past bills and tenure.
    features = records.drop(columns=["customerID", "TotalCharges-", "churn"])
    features = features.drop(columns=[c for c in features if c.endswith("X")])
    # Tenure is a month count even though this file spells its name in lowercase.
    for column in features:
        if column[0].isupper() or column == "tenure":
            features[column] = pd.to_numeric(features[column], errors="coerce")
    return features, records["churn"].eq("Yes")


def fit_model(features, churn):
    numeric = features.select_dtypes(include="number").columns
    symbolic = features.columns.difference(numeric)
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Unknown"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(preprocess, LogisticRegression(max_iter=1000))
    train, test, train_churn, test_churn = train_test_split(
        features, churn, test_size=0.25, random_state=42, stratify=churn
    )
    model.fit(train, train_churn)
    auc = roc_auc_score(test_churn, model.predict_proba(test)[:, 1])
    return model.fit(features, churn), auc


def report_discount(model, features, baseline):
    # A bill must be known to compute the customer's offer and its cost.
    known = features[PRICE].notna()
    discounted = features.loc[known].copy()
    monthly_cost = discounted[PRICE] * DISCOUNT
    discounted[PRICE] -= monthly_cost
    reduction = baseline.loc[known] - pd.Series(
        model.predict_proba(discounted)[:, 1], index=discounted.index
    )

    results = []
    for column, groups in DEMOGRAPHICS.items():
        for value, label in groups.items():
            members = discounted[column].eq(value)
            count = int(members.sum())
            cost = monthly_cost.loc[members].sum()
            if cost > 0:
                saved = reduction.loc[members].sum()
                risk = baseline.loc[known].loc[members].mean()
                results.append((1000 * saved / cost, label, count, cost, saved, risk))

    results.sort(reverse=True)
    efficiency, label, count, cost, saved, risk = results[0]
    print("1. Who should get the 10% monthly discount?")
    if saved > 0:
        print(f"   First choice for a pilot under a tight budget: {label.lower()}.")
    else:
        print("   The model projects no churn reduction from the discount in any group.")
    print("   I ranked eight demographic groups by projected fewer churns per $1,000")
    print("   of monthly discounts, assuming everyone in the chosen group receives it.")
    print(f"   Top-ranked group: {label} ({count:,} customers).")
    print(f"   Projected churn: {risk:.1%} before, {risk - saved / count:.1%} with the discount.")
    print(f"   Projected fewer churns: {saved:+.1f} at a monthly bill credit of "
          f"${cost:,.0f} ({efficiency:+.2f} fewer churns per $1,000).")
    print("   Group comparison (projected fewer churns per $1,000 of monthly credits):")
    for score, group, *_ in results:
        print(f"     {group}: {score:+.2f}")
    most_saved = max(results, key=lambda result: result[4])
    if most_saved[1] != label and most_saved[4] > 0:
        _, broad_group, _, broad_cost, broad_saved, _ = most_saved
        print(f"   For the largest total reduction, {broad_group.lower()} lead with "
              f"{broad_saved:.1f} fewer churns at ${broad_cost:,.0f} per month.")


def report_free_line(model, features, baseline):
    seniors = features["SeniorCitizen"].eq(1)
    eligible = seniors & features["phoneService"].eq("Yes") & features["multipleLines"].eq("No")
    upgraded = features.loc[eligible].copy()
    upgraded["multipleLines"] = "Yes"
    # A free second line changes the service and leaves the monthly bill at its current price.
    with_offer = baseline.copy()
    with_offer.loc[eligible] = model.predict_proba(upgraded)[:, 1]

    print("\n2. How much would a free second line change senior churn?")
    print(f"   {eligible.sum():,} of {seniors.sum():,} seniors have exactly one line.")
    print("   The estimate assumes all eligible seniors accept and their bills stay the same.")
    for label, members in [("Eligible seniors", eligible), ("All seniors", seniors)]:
        before = baseline.loc[members].mean()
        after = with_offer.loc[members].mean()
        print(f"   {label}: {before:.1%} before, {after:.1%} with the offer "
              f"({100 * (after - before):+.2f} percentage points).")
    change = (with_offer - baseline).loc[seniors].sum()
    direction = "more" if change > 0 else "fewer"
    print(f"   That amounts to about {abs(change):.0f} {direction} seniors leaving.")


def main():
    features, churn = load_data()
    model, auc = fit_model(features, churn)
    baseline = pd.Series(model.predict_proba(features)[:, 1], index=features.index)
    report_discount(model, features, baseline)
    report_free_line(model, features, baseline)
    print("\nBoth estimates come from historical billing and service patterns.")
    print(f"The model's held-out churn ranking score (ROC AUC) was {auc:.2f}.")
    print("The records do not show who received either offer, so the actual effect and")
    print("take-up are unknown. Use a randomized pilot with a comparison group to measure them.")
    print("Projected churn refers to the period captured by the records. Only the bill credit")
    print("is a monthly figure.")


if __name__ == "__main__":
    main()
