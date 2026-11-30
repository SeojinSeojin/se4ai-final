"""Find high-bill retention candidates and estimate churn for an example signup."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_telco_01_remember import DATA, SERVICES
from demo_telco_02_remember import BILL

NUMERIC = [BILL, "tenure"]
CATEGORICAL = ["contract", "paperlessBilling", "paymentMethod", *SERVICES]
FEATURES = NUMERIC + CATEGORICAL


def print_retention_candidates(customers, risk):
    cutoff = customers[BILL].quantile(0.75)
    high_bills = customers.assign(risk=risk).loc[customers[BILL].ge(cutoff)]
    candidates = high_bills.sort_values(["risk", BILL], ascending=False).head(5)

    print("Which high-paying customers are most at risk of leaving?")
    print(f"  These five have the highest estimated churn chances among customers "
          f"in the top quarter by monthly bill (${cutoff:,.2f} or more, including ties).")
    for _, customer in candidates.iterrows():
        print(f"  {customer['customerID']} — ${customer[BILL]:,.2f}/month, "
              f"{customer['risk']:.0%} estimated churn chance.")
    print("  Each score comes from a model trained without that customer's record. "
          "Use this historical list as an example of how to prioritize current accounts.")


def print_new_customer(model):
    example = pd.DataFrame([{
        BILL: 85.00,
        "tenure": 1,
        "contract": "Month_to_month",
        "phoneService": "Yes",
        "internetService": "Fiber_optic",
    }]).reindex(columns=FEATURES).astype(dict.fromkeys(CATEGORICAL, "object"))
    risk = model.predict_proba(example)[0, 1]

    print("\nHow likely is a new customer to leave in the next year?")
    print("  The file gives no 12-month follow-up, so it cannot support a one-year probability.")
    print("  No new customer details were supplied. Assume a customer one month into "
          "a month-to-month plan with phone and fiber internet at $85/month.")
    print(f"  For that example, the model estimates a {risk:.0%} chance of the churn "
          "outcome recorded in this file. Other plan details were treated as unknown.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # Tenure represents months, as in the earlier telecom demos.
    customers[NUMERIC] = customers[NUMERIC].apply(pd.to_numeric, errors="coerce")
    features = customers[FEATURES]
    left = customers["churn"].eq("Yes")

    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    risk = cross_val_predict(model, features, left, cv=folds, method="predict_proba")[:, 1]
    print_retention_candidates(customers, risk)
    print_new_customer(model.fit(features, left))


if __name__ == "__main__":
    main()
