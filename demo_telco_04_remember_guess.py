"""Rank retention prospects and score an example or supplied customer profile."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "MonthlyCharges-"
EXAMPLE = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "partner": "No",
    "dependents": "No",
    "tenure": "0",
    "phoneService": "Yes",
    "multipleLines": "No",
    "internetService": "Fiber_optic",
    "onlineSecurity": "No",
    "onlineBackup": "No",
    "deviceProtection": "No",
    "techSupport": "No",
    "streamingTV": "Yes",
    "streamingMovies": "No",
    "contract": "Month_to_month",
    "paperlessBilling": "Yes",
    "paymentMethod": "Electronic_check",
    MONTHLY: 90,
    "TotalCharges-": 0,
}


def prepare_features(frame, columns):
    features = frame.reindex(columns=columns).replace(r"^\s*(?:\?)?\s*$", np.nan, regex=True)
    for name in columns:
        if name[0].isupper():
            features[name] = pd.to_numeric(features[name], errors="coerce")
        else:
            features[name] = features[name].map(
                lambda value: str(value) if pd.notna(value) else np.nan
            )
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, help="JSON file with a customer profile keyed by CSV headers")
    args = parser.parse_args()
    profile = EXAMPLE
    if args.profile:
        profile = json.loads(args.profile.read_text(encoding="utf-8"))
        if not isinstance(profile, dict):
            parser.error("The profile must be a JSON object.")

    customers = pd.read_csv(DATA, dtype=str, na_values="?").dropna(subset=["churn"])
    columns = [
        name for name in customers.columns
        if name not in {"customerID", "churn"} and not name.endswith("X")
    ]
    if args.profile and not set(profile).intersection(columns):
        parser.error("The profile must include at least one recognized customer field.")

    features = prepare_features(customers, columns)
    churned = customers["churn"].eq("Yes").astype(int)
    numeric = [name for name in columns if name[0].isupper()]
    symbolic = [name for name in columns if name[0].islower()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
        ), symbolic),
    ])
    model = make_pipeline(preprocess, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    risk = cross_val_predict(model, features, churned, cv=folds, method="predict_proba")[:, 1]

    prospects = pd.DataFrame({
        "Customer ID": customers["customerID"],
        "Monthly bill": features[MONTHLY],
        "Estimated churn risk": risk,
    })
    prospects = prospects.loc[churned.eq(0)].dropna(subset=["Monthly bill"]).copy()
    prospects["Monthly bill weighted by risk"] = (
        prospects["Monthly bill"] * prospects["Estimated churn risk"]
    )
    priority_accounts = prospects.nlargest(10, "Monthly bill weighted by risk")

    print("1. Which high-paying customers should John contact first?")
    print("These 10 accounts were marked as still with the company in the data.")
    print("Rank combines the monthly bill and estimated churn risk by multiplying them.")
    print(priority_accounts.to_string(index=False, formatters={
        "Monthly bill": "${:,.2f}".format,
        "Estimated churn risk": "{:.0%}".format,
        "Monthly bill weighted by risk": "${:,.2f}".format,
    }))
    print("On held-out records, the model ranked a customer who left above a customer")
    print(f"who stayed about {roc_auc_score(churned, risk):.0%} of the time.")

    model.fit(features, churned)
    new_features = prepare_features(pd.DataFrame([profile]), columns)
    new_risk = model.predict_proba(new_features)[0, 1]
    print("\n2. How likely is the new customer to leave in the next year?")
    if not args.profile:
        print("No profile was supplied. This example is a new customer with a $90 monthly")
        print("bill, fiber internet, a month-to-month contract and no tech support.")
    elif new_features.isna().any(axis=None):
        print("The model fills in missing fields using typical values from the data.")
    print(f"Estimated churn risk for this profile is {new_risk:.0%} on the dataset's churn measure.")
    print("The file gives no observation dates or 12-month follow-up period, so it")
    print("cannot support a 12-month probability. Use the score as a retention signal.")


if __name__ == "__main__":
    main()
