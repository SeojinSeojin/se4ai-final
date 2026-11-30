"""Shortlist high-bill accounts and illustrate churn scoring for a new signup."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import TELCO_DATA


def main():
    customers = load_customers(TELCO_DATA)
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    left = customers["churn"].eq("Yes")
    # Account IDs and accumulated charges add no useful signup information.
    features = customers.drop(columns=["customerID", "churn", "TotalCharges"]).copy()
    features["tenure"] = pd.to_numeric(features["tenure"], errors="coerce")
    numeric = ["SeniorCitizen", "MonthlyCharges", "tenure"]
    symbolic = features.columns.drop(numeric)
    prepare = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    model = make_pipeline(prepare, LogisticRegression(max_iter=1000))

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_predict(model, features, left, cv=folds, method="predict_proba")[:, 1]
    cutoff = customers["MonthlyCharges"].quantile(0.75)
    candidates = customers.assign(risk=scores).loc[
        ~left & customers["MonthlyCharges"].ge(cutoff)
    ]
    shortlist = candidates.sort_values(["risk", "MonthlyCharges"], ascending=False).head(10)

    print("Which high-paying customers are most at risk of leaving?")
    print(f"Start with these accounts recorded as staying. They pay at least ${cutoff:.2f} "
          "per month, the cutoff for the highest-billing quarter.")
    print("The list starts with the highest model scores for recorded churn within that group.")
    print("Confirm the accounts are still active before making offers.")
    for account in shortlist.itertuples(index=False):
        print(f"  {account.customerID} | ${account.MonthlyCharges:.2f}/month | "
              f"{account.risk:.0%} churn score")

    # Illustrate the score with a synthetic signup that has completed one month.
    new_customer = pd.DataFrame([{
        "gender": "Female", "SeniorCitizen": 0, "partner": "No", "dependents": "No",
        "tenure": 1, "phoneService": "Yes", "multipleLines": "No",
        "internetService": "Fiber_optic", "onlineSecurity": "No", "onlineBackup": "No",
        "deviceProtection": "No", "techSupport": "No", "streamingTV": "No",
        "streamingMovies": "No", "contract": "Month_to_month",
        "paperlessBilling": "Yes", "paymentMethod": "Electronic_check", "MonthlyCharges": 75.0,
    }])
    model.fit(features, left)
    risk = model.predict_proba(new_customer[features.columns])[0, 1]
    print("\nHow likely is a new customer to leave in the next year?")
    print("The file has no 12-month follow-up, so it cannot establish an annual churn probability.")
    print("No new customer details were supplied, so this example uses a hypothetical account.")
    print("After one month, a customer on a $75 month-to-month fiber plan with one phone "
          "line, no add-ons, paperless billing and electronic check payment has a "
          f"churn score of {risk:.0%} for the outcome recorded in this dataset.")


if __name__ == "__main__":
    main()
