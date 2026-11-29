"""Shortlist high-paying customers and score an example new account."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CUSTOMER_ID = "customerID"
CHURN = "churn"
MONTHLY_BILL = "MonthlyCharges-"
EXAMPLE = {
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
    MONTHLY_BILL: 75.0,
    "TotalCharges-": 75.0,
}


def prepare_features(frame, numeric, symbolic):
    features = frame[numeric + symbolic].replace(["?", ""], np.nan)
    for column in numeric:
        features[column] = pd.to_numeric(features[column])
    for column in symbolic:
        features[column] = features[column].map(str, na_action="ignore")
    return features


def print_shortlist(customers, probabilities):
    active = customers.loc[customers[CHURN].eq("No"), [CUSTOMER_ID, MONTHLY_BILL]].copy()
    active["risk"] = probabilities[customers[CHURN].eq("No").to_numpy()]
    active = active.dropna(subset=[MONTHLY_BILL])
    bill_cutoff = active[MONTHLY_BILL].quantile(0.75)
    risk_cutoff = active["risk"].quantile(0.75)
    candidates = active.loc[
        active[MONTHLY_BILL].ge(bill_cutoff) & active["risk"].ge(risk_cutoff)
    ].sort_values(["risk", MONTHLY_BILL, CUSTOMER_ID], ascending=[False, False, True])

    print("1. Which high-paying customers should we contact first?")
    print(
        f"Among {len(active):,} accounts marked active with a known bill, "
        f"{len(candidates):,} are in the top quarter for both monthly bill "
        f"(${bill_cutoff:,.2f} or higher) and estimated churn risk "
        f"({risk_cutoff:.1%} or higher)."
    )
    print("Start with these accounts, ordered by estimated risk.")
    print(f"{'Customer ID':<16} {'Monthly bill':>12} {'Churn score':>12}")
    for customer_id, bill, risk in candidates.head(10).itertuples(index=False, name=None):
        print(f"{customer_id:<16} {f'${bill:,.2f}':>12} {risk:>12.1%}")
    print("Check that these accounts are still active before contacting them.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        type=Path,
        help="JSON object with customer fields named as in the CSV. Omitted fields are missing.",
    )
    args = parser.parse_args()

    customers = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    customers = customers.loc[customers[CHURN].isin(["Yes", "No"])].copy()
    columns = [
        column for column in customers
        if column not in (CUSTOMER_ID, CHURN) and not column.endswith("X")
    ]
    # The spend goals are observed billing inputs for this churn prediction.
    numeric = [column for column in columns if column[0].isupper()]
    symbolic = [column for column in columns if not column[0].isupper()]
    features = prepare_features(customers, numeric, symbolic)
    outcome = customers[CHURN].eq("Yes")
    customers[MONTHLY_BILL] = features[MONTHLY_BILL]

    profile = EXAMPLE
    if args.profile:
        try:
            profile = json.loads(args.profile.read_text(encoding="utf-8"))
            if not isinstance(profile, dict) or not profile:
                raise ValueError("the profile must be a nonempty JSON object")
            unknown = profile.keys() - set(columns)
            if unknown:
                raise ValueError(f"unknown fields: {', '.join(sorted(unknown))}")
            if any(isinstance(value, (dict, list)) for value in profile.values()):
                raise ValueError("field values must be scalar or null")
        except (OSError, ValueError) as error:
            parser.error(str(error))
    try:
        new_customer = prepare_features(
            pd.DataFrame([profile], columns=columns).fillna(np.nan), numeric, symbolic
        )
    except (TypeError, ValueError) as error:
        parser.error(f"invalid profile: {error}")

    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
        ), symbolic),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probabilities = cross_val_predict(model, features, outcome, cv=folds, method="predict_proba")[:, 1]
    print_shortlist(customers, probabilities)

    model.fit(features, outcome)
    risk = model.predict_proba(new_customer)[0, 1]
    print("\n2. How likely is the new customer to leave in the next year?")
    if args.profile:
        print(f"Customer profile from {args.profile}.")
    else:
        print(
            "Illustrative customer with one month of service, a $75 monthly bill, "
            "a month-to-month contract, fiber internet and no add-ons."
        )
    print(f"Estimated chance of matching the dataset's churn label: {risk:.1%}.")
    print(
        "A 12-month chance cannot be estimated from this file because it has no dated "
        "outcomes or defined follow-up window. Use this score as a relative risk signal."
    )
    print(
        f"In held-out checks, the model scored a randomly chosen churner higher than "
        f"a randomly chosen non-churner about {roc_auc_score(outcome, probabilities):.0%} "
        f"of the time (Brier score {brier_score_loss(outcome, probabilities):.3f}, lower is better)."
    )


if __name__ == "__main__":
    main()
