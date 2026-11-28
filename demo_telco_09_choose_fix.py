"""Screen two retention offers using the historical Telco churn snapshot."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEMOGRAPHICS = ["SeniorCitizen", "gender", "partner", "dependents"]
BILL = "MonthlyCharges-"


def churn_model(columns):
    numeric = [column for column in columns if column[0].isupper()]
    symbolic = [column for column in columns if column not in numeric]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    return make_pipeline(preprocess, LogisticRegression(max_iter=1000))


def choose_discount(customers):
    features = customers.drop(columns=["customerID", "churn", "TotalCharges-"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    risk = cross_val_predict(churn_model(features.columns), features, customers["churn"],
                             cv=cv, method="predict_proba")[:, 1]
    labels = {
        "SeniorCitizen": {0: "Non-seniors", 1: "Seniors"},
        "gender": {"Female": "Women", "Male": "Men"},
        "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
        "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
    }
    ranked = []
    for column, groups in labels.items():
        for value, label in groups.items():
            members = customers[column].eq(value)
            cost = 0.10 * customers.loc[members, BILL].sum()
            ranked.append((risk[members].sum() / cost, label, members.sum(), cost,
                           risk[members].mean()))
    ranked.sort(reverse=True)
    _, label, count, cost, estimate = ranked[0]
    print("1. Who should get the 10% monthly discount?")
    print(f"Start with {label.lower()} as the single demographic for a pilot.")
    print(f"They cover {count:,} accounts, with {estimate:.1%} modeled churn risk "
          f"in the historical snapshot and a projected discount cost of "
          f"${cost:,.0f} per month at full coverage.")
    print("Historical churn risk per $1,000 of monthly discounts, highest first")
    for score, label, _, _, _ in ranked:
        print(f"  {label:<30} {1000 * score:5.1f}")
    print("This ranking favors the most at-risk accounts per discount dollar, "
          "assuming the offer saves the same share of at-risk customers in each group.")
    print("The records contain no discount trial. Use a randomized holdout in the "
          "recommended group to measure how many cancellations the offer prevents.")


def line_rates(seniors):
    columns = [*DEMOGRAPHICS[1:], "multipleLines"]
    model = churn_model(columns).fit(seniors[columns], seniors["churn"])
    eligible = seniors.loc[seniors["multipleLines"].eq("No"), columns]
    return np.array([
        model.predict_proba(eligible.assign(multipleLines=status))[:, 1].mean()
        for status in ("No", "Yes")
    ])


def assess_free_line(customers):
    seniors = customers.loc[customers["SeniorCitizen"].eq(1)]
    phone_customers = seniors.loc[seniors["phoneService"].eq("Yes")
                                  & seniors["multipleLines"].isin(["No", "Yes"])]
    eligible = phone_customers["multipleLines"].eq("No").sum()
    single, multiple = line_rates(phone_customers)
    rng = np.random.default_rng(42)
    changes = []
    for _ in range(300):
        sample = phone_customers.iloc[rng.integers(len(phone_customers), size=len(phone_customers))]
        before, after = line_rates(sample)
        changes.append(before - after)
    low, high = np.percentile(changes, [2.5, 97.5]) * 100
    print("\n2. Would a free additional phone line reduce senior churn?")
    print(f"{eligible:,} of {len(seniors):,} seniors have one phone line and qualify "
          "under the assumption that the offer adds a second line.")
    print(f"For those customers, the historical comparison estimates {single:.1%} "
          f"churn with one line and {multiple:.1%} with multiple lines, after adjusting "
          "for gender, partner status and dependents.")
    print(f"Estimated change in churn: {(multiple - single) * 100:+.1f} percentage points "
          f"(95% bootstrap interval {(-high):+.1f} to {(-low):+.1f}).")
    print("The data show who had multiple lines. They contain no free-line offer or "
          "take-up data, and customers chose their plans. The actual churn improvement "
          "from the free offer is unknown.")


def main():
    customers = pd.read_csv(DATA, na_values=["?", " "])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["churn"] = customers["churn"].eq("Yes").astype(int)
    customers[BILL] = pd.to_numeric(customers[BILL], errors="coerce")
    customers[BILL] = customers[BILL].fillna(customers[BILL].median())
    choose_discount(customers)
    assess_free_line(customers)


if __name__ == "__main__":
    main()
