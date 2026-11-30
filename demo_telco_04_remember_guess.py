"""Prioritize retention outreach and score an example new customer."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CUSTOMER_ID = "customerID"
MONTHLY_BILL = "MonthlyCharges-"
CHURN = "churn"

# No new-customer profile was supplied. Replace these values to score another.
EXAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "partner": "No",
    "dependents": "No",
    "tenure": "1",
    "phoneService": "Yes",
    "multipleLines": "No",
    "internetService": "Fiber_optic",
    "onlineSecurity": "No",
    "onlineBackup": "No",
    "deviceProtection": "No",
    "techSupport": "No",
    "streamingTV": "No",
    "streamingMovies": "No",
    "contract": "Month_to_month",
    "paperlessBilling": "Yes",
    "paymentMethod": "Electronic_check",
    "MonthlyCharges-": 75.0,
    "TotalCharges-": 75.0,
}


def prepare_features(rows, numeric_columns):
    rows = rows.replace(r"^\s*$|^\s*\?\s*$", np.nan, regex=True)
    for column in numeric_columns:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    return rows


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.loc[customers[CHURN].isin(["Yes", "No"])].copy()
    target = customers[CHURN].eq("Yes")
    feature_columns = [
        column for column in customers
        if column not in {CUSTOMER_ID, CHURN} and not column.endswith("X")
    ]
    # In MOOT, initial capitals identify numbers. Goal suffixes are retained
    # in the column names and do not change the recorded amounts.
    numeric = [column for column in feature_columns if column[0].isupper()]
    symbolic = [column for column in feature_columns if column not in numeric]
    features = prepare_features(customers[feature_columns], numeric)

    preprocessing = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categories", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Score each recorded account with a model trained on other accounts.
    scores = cross_val_predict(model, features, target, cv=folds, method="predict_proba")[:, 1]

    outreach = customers[[CUSTOMER_ID]].assign(
        monthly_bill=features[MONTHLY_BILL], churn_score=scores
    )
    outreach = outreach.loc[~target].dropna(subset=["monthly_bill"])
    high_bill = outreach["monthly_bill"].quantile(0.75)
    shortlist = (
        outreach.loc[outreach["monthly_bill"].ge(high_bill)]
        .sort_values(["churn_score", "monthly_bill", CUSTOMER_ID],
                     ascending=[False, False, True])
        .head(10)
    )
    print("Which high-paying customers should we contact first?")
    print("Among customers recorded as staying, the top quarter by monthly bill")
    print(f"starts at ${high_bill:,.2f}. These 10 have the highest estimated")
    print("churn risk in that group.")
    print()
    print(f"{'Customer ID':<16}{'Monthly bill ($)':>17}{'Churn estimate':>17}")
    for account in shortlist.itertuples(index=False):
        print(f"{account.customerID:<16}{account.monthly_bill:>13,.2f} "
              f"{account.churn_score:>16.1%}")

    model.fit(features, target)
    example = pd.DataFrame([EXAMPLE_CUSTOMER], columns=feature_columns)
    example = prepare_features(example, numeric)
    chance = model.predict_proba(example)[0, 1]
    print()
    print("How likely is a new customer to leave in the next year?")
    print("No customer details were supplied, so this example assumes one month")
    print("of service, a $75 monthly bill, fiber internet, a month-to-month plan,")
    print("and no online security or tech support add-ons.")
    print(f"The model estimates {chance:.1%} churn risk for that example using")
    print("the churn outcome recorded in the file. The CSV has no dated outcomes")
    print("or 12-month follow-up, so a next-year probability cannot be estimated")
    print("from these data.")


if __name__ == "__main__":
    main()
