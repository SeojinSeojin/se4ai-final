"""Find high-bill retention prospects and score an example new customer."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import GROUPS


BILL = "MonthlyCharges-"
NUMERIC = ["tenure", BILL]
FIELDS = [*NUMERIC, *GROUPS]


def report_prospects(customers, scores):
    cutoff = customers[BILL].quantile(0.75)
    active = customers.loc[customers["churn"].eq("No") & customers[BILL].ge(cutoff)]
    shortlist = (
        active.assign(risk=scores)
        .sort_values(["risk", BILL, "customerID"], ascending=[False, False, True])
        .head(10)
    )
    print("Which high-paying customers should we contact first?")
    print(f"  Among {len(active):,} customers recorded as staying with bills in the "
          f"top quarter (at least ${cutoff:.2f}/month), start with these "
          f"{len(shortlist)}. They most closely resemble customers who left.")
    print("  Account | Monthly bill | Estimated churn risk")
    for _, customer in shortlist.iterrows():
        print(f"  {customer['customerID']} | ${customer[BILL]:.2f} | {customer['risk']:.1%}")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers[NUMERIC] = customers[NUMERIC].apply(pd.to_numeric, errors="coerce")
    features = customers[FIELDS]
    left = customers["churn"].eq("Yes")
    model = make_pipeline(
        ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
             NUMERIC),
            ("plans", OneHotEncoder(handle_unknown="ignore"), list(GROUPS)),
        ]),
        LogisticRegression(max_iter=500),
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Score each account with a model trained without that account.
    probabilities = cross_val_predict(model, features, left, cv=folds, method="predict_proba")
    report_prospects(customers, pd.Series(probabilities[:, 1], index=customers.index))

    example = pd.DataFrame([{
        "tenure": 1, BILL: 85.0, "contract": "Month_to_month",
        "internetService": "Fiber_optic", "techSupport": "No",
        "onlineSecurity": "No", "paymentMethod": "Electronic_check",
    }], columns=FIELDS)
    chance = model.fit(features, left).predict_proba(example)[0, 1]
    print("\nHow likely is a new customer to leave in the next year?")
    print("  A 12-month probability requires a year of follow-up from sign-up. "
          "This file gives one churn status per account and has no such follow-up.")
    print("  Example new customer after one month with us, paying $85/month "
          "for fiber on a month-to-month contract, using electronic check "
          "and without tech support or online security.")
    print(f"  The model estimates {chance:.1%} churn risk on the same basis as "
          f"the recorded churn status. The overall recorded churn rate was {left.mean():.1%}.")


if __name__ == "__main__":
    main()
