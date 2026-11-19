"""Prioritize retention outreach and estimate churn for an example customer."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_BILL = "MonthlyCharges-"

# One month of service gives the example an observed tenure category.
# Omitted fields are treated as unknown.
NEW_CUSTOMER = {
    "tenure": "1",
    "phoneService": "Yes",
    "internetService": "Fiber_optic",
    "contract": "Month_to_month",
    "paymentMethod": "Electronic_check",
    MONTHLY_BILL: 85.00,
}


def prepare_features(records, numeric, symbolic):
    features = records.reindex(columns=[*numeric, *symbolic]).replace(
        r"^\s*(?:\?)?\s*$", float("nan"), regex=True
    )
    for column in numeric:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    for column in symbolic:
        features[column] = features[column].astype("object").fillna("Unknown").astype(str)
    return features


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    left = customers["churn"].eq("Yes")
    # Monthly and lifetime charges have MOOT objective markers. The monthly
    # bill is a predictor here, and the shortlist uses it as recurring revenue.
    # Lifetime charges are omitted so the model can also score new accounts.
    predictors = [
        column for column in customers
        if column not in {"churn", "customerID", "TotalCharges-"} and not column.endswith("X")
    ]
    numeric = [column for column in predictors if column[0].isupper()]
    symbolic = [column for column in predictors if column[0].islower()]
    features = prepare_features(customers, numeric, symbolic)

    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    model = make_pipeline(preprocess, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    risk = cross_val_predict(model, features, left, cv=folds, method="predict_proba")[:, 1]

    active = customers[["customerID"]].assign(monthly_bill=features[MONTHLY_BILL], risk=risk)
    active = active.loc[~left].dropna(subset=["monthly_bill"])
    cutoff = active["monthly_bill"].quantile(0.75)
    high_bills = active.loc[active["monthly_bill"].ge(cutoff)]
    shortlist = high_bills.sort_values(
        ["risk", "monthly_bill", "customerID"], ascending=[False, False, True]
    ).head(10)

    print("Which high-paying customers are most at risk of leaving?")
    print(f"Start with these {len(shortlist)} customers who were still subscribed in the data.")
    print("They have the highest estimated risk among customers in the top quarter")
    print(f"by monthly bill, including ties at the ${cutoff:,.2f} cutoff.")
    print(f"{'Customer ID':<18}{'Monthly bill':>14}{'Churn estimate':>17}")
    for customer in shortlist.itertuples(index=False):
        bill = f"${customer.monthly_bill:,.2f}"
        print(f"{customer.customerID:<18}{bill:>14}{customer.risk:>17.0%}")
    print("Each estimate comes from a model trained without that customer's record.")

    model.fit(features, left)
    example = prepare_features(pd.DataFrame([NEW_CUSTOMER]), numeric, symbolic)
    probability = model.predict_proba(example)[0, 1]
    print("\nHow likely is a new customer to leave in the next year?")
    print("Example profile, since no customer details were supplied")
    print("  One month of service, phone and fiber internet, month-to-month contract,")
    print("  electronic check, and an $85 monthly bill.")
    print(f"Estimated churn risk for this profile, using the dataset's churn label: {probability:.0%}.")
    print("The data has no dates or 12-month follow-up, so a one-year probability")
    print("can't be estimated from it. Use the score as a relative indicator of churn risk.")


if __name__ == "__main__":
    main()
