"""Rank retention candidates and score a new customer from the telco CSV."""

import argparse
import json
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
MONTHLY_CHARGE = "MonthlyCharges-"
EXAMPLE_CUSTOMER = {
    "tenure": "0",
    "phoneService": "Yes",
    "internetService": "Fiber_optic",
    "contract": "Month_to_month",
    "techSupport": "No",
    MONTHLY_CHARGE: 90,
}


def prepare_features(rows, columns, numeric):
    features = rows.reindex(columns=columns).replace({"?": np.nan, None: np.nan})
    for column in numeric:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    for column in features.columns.difference(numeric):
        features[column] = features[column].map(str, na_action="ignore")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--customer-json",
        type=json.loads,
        help="New customer as a JSON object using CSV field names. Omitted fields are imputed.",
    )
    args = parser.parse_args()

    rows = pd.read_csv(DATA, dtype=str, na_values="?")
    rows = rows.loc[rows["churn"].isin(["Yes", "No"])].reset_index(drop=True)
    churned = rows["churn"].eq("Yes")
    # Lifetime charges are unavailable at signup. IDs only identify shortlist entries.
    excluded = {"customerID", "churn", "TotalCharges-"}
    columns = [name for name in rows if name not in excluded and not name.endswith("X")]
    numeric = [name for name in columns if name[0].isupper()]
    symbolic = [name for name in columns if name not in numeric]

    profile = EXAMPLE_CUSTOMER if args.customer_json is None else args.customer_json
    if not isinstance(profile, dict) or not profile:
        parser.error("--customer-json must be a nonempty JSON object")
    unknown = sorted(set(profile) - set(columns))
    if unknown:
        parser.error("unsupported customer fields: " + ", ".join(unknown))
    if any(isinstance(value, (dict, list)) for value in profile.values()):
        parser.error("customer fields must contain single values")

    features = prepare_features(rows, columns, numeric)
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    risks = cross_val_predict(model, features, churned, cv=folds, method="predict_proba")[:, 1]

    print("The CSV records whether customers left, but gives no dates or 12-month follow-up.")
    print("The percentages below estimate churn under the CSV's recorded outcome.")
    print("A next-year probability would require customers tracked for 12 months from scoring.")

    print("\nWhich high-paying customers should John contact first?")
    candidates = rows.loc[~churned, ["customerID", "contract"]].copy()
    candidates["bill"] = features.loc[candidates.index, MONTHLY_CHARGE]
    candidates["risk"] = risks[candidates.index]
    cutoff = candidates["bill"].quantile(0.75)
    shortlist = candidates.loc[candidates["bill"].ge(cutoff)].sort_values(
        ["risk", "bill", "customerID"], ascending=[False, False, True]
    ).head(10)
    print(f"Among accounts recorded as staying, the top quarter by monthly bill starts at ${cutoff:,.2f}.")
    print("Start with these accounts, ordered by estimated churn risk.")
    print("Each account was scored using a model trained on other customers.")
    print(f"{'Customer ID':<15} {'Monthly bill':>12} {'Churn estimate':>16}  Contract")
    for account in shortlist.itertuples(index=False):
        contract = account.contract.replace("_", " ").replace("Month to month", "Month-to-month")
        bill = f"${account.bill:,.2f}"
        print(f"{account.customerID:<15} {bill:>12} {account.risk:>16.0%}  {contract}")

    model.fit(features, churned)
    new_customer = prepare_features(pd.DataFrame([profile]).astype(object), columns, numeric)
    risk = model.predict_proba(new_customer)[0, 1]
    print("\nHow likely is the new customer to leave in the next year?")
    print("The next-year probability is unknown from this data.")
    if args.customer_json is None:
        print("No profile was supplied. This example is a new month-to-month fiber customer")
        print("paying $90 per month, with phone service and no tech support.")
    print(f"For the outcome recorded in the CSV, the model estimates {risk:.0%} churn risk")
    print(f"for this profile. Across all customers in the CSV, {churned.mean():.0%} left.")
    print("Missing profile fields use typical values from the training data.")
    if args.customer_json is None:
        print("Pass the real customer's details with --customer-json to score their profile.")


if __name__ == "__main__":
    main()
