"""Prioritize retention outreach and score an example new telecom account."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_BILL = "MonthlyCharges-"
# Replace these example values with the new customer's signup details.
NEW_CUSTOMER = {
    "phoneService": "Yes",
    "multipleLines": "Yes",
    "internetService": "Fiber_optic",
    "onlineSecurity": "No",
    "onlineBackup": "No",
    "deviceProtection": "No",
    "techSupport": "No",
    "streamingTV": "Yes",
    "streamingMovies": "Yes",
    "contract": "Month_to_month",
    "paperlessBilling": "Yes",
    "paymentMethod": "Electronic_check",
    MONTHLY_BILL: 95.0,
}


def prepare_features(frame, columns):
    features = frame.reindex(columns=columns).replace("?", float("nan"))
    for column in columns:
        if column[0].isupper():
            features[column] = pd.to_numeric(features[column], errors="coerce")
    return features


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # Use plan and billing details that can also be supplied at signup.
    columns = [column for column in NEW_CUSTOMER if not column.endswith("X")]
    numeric = [column for column in columns if column[0].isupper()]
    symbolic = [column for column in columns if column[0].islower()]
    features = prepare_features(customers, columns)
    churned = customers["churn"].eq("Yes")
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Unknown"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    customers["risk"] = cross_val_predict(
        model, features, churned, cv=folds, method="predict_proba"
    )[:, 1]

    candidates = customers.loc[~churned].copy()
    candidates[MONTHLY_BILL] = features.loc[candidates.index, MONTHLY_BILL]
    cutoff = candidates[MONTHLY_BILL].quantile(0.75)
    shortlist = (
        candidates.loc[candidates[MONTHLY_BILL].ge(cutoff)]
        .sort_values(["risk", MONTHLY_BILL, "customerID"], ascending=[False, False, True])
        .head(10)
    )

    print("Which high-paying customers are most at risk?")
    print(f"Start with these {len(shortlist)} accounts from the highest-paying quarter")
    print(f"of customers recorded as staying (monthly bill of at least ${cutoff:,.2f}).")
    print("The highest estimated risk comes first. Each account was scored using")
    print("a model trained on other accounts. Confirm account status before outreach.")
    print()
    print(f"{'Customer ID':<16} {'Monthly bill':>12} {'Churn estimate':>15}")
    for customer_id, bill, risk in shortlist[["customerID", MONTHLY_BILL, "risk"]].itertuples(
        index=False, name=None
    ):
        monthly_bill = f"${bill:,.2f}"
        print(f"{customer_id:<16} {monthly_bill:>12} {risk:>14.1%}")

    model.fit(features, churned)
    new_features = prepare_features(pd.DataFrame([NEW_CUSTOMER]), columns)
    risk = model.predict_proba(new_features)[0, 1]
    print("\nHow likely is a new customer to leave in the next year?")
    print("The file has churn labels but no dates or documented follow-up period,")
    print("so it cannot establish a 12-month probability.")
    print("Using the signup details in NEW_CUSTOMER, the model estimates a")
    print(f"{risk:.0%} probability on the dataset's churn measure.")
    print(f"For context, {churned.mean():.0%} of accounts in the file were labeled as churned.")
    print("Set NEW_CUSTOMER to the actual signup details to score a different account.")


if __name__ == "__main__":
    main()
