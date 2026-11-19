"""Shortlist high-bill customers and score an example new signup."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_telco_01_remember import DATA, GROUP_FIELDS

BILL = "MonthlyCharges-"
NUMERIC = ["tenure", BILL]
FEATURES = [*GROUP_FIELDS, *NUMERIC]


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers[NUMERIC] = customers[NUMERIC].apply(pd.to_numeric, errors="coerce")
    features = customers[FEATURES]
    left = customers["churn"].eq("Yes")
    preprocessing = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        (OneHotEncoder(handle_unknown="ignore"), list(GROUP_FIELDS)),
    )
    model = make_pipeline(preprocessing, LogisticRegression())

    # Score each existing customer with a model trained on other customers.
    customers["risk"] = cross_val_predict(model, features, left, cv=5, method="predict_proba")[:, 1]
    active = customers.loc[~left & customers[BILL].notna()]
    cutoff = active[BILL].quantile(0.75)
    shortlist = active.loc[active[BILL].ge(cutoff)].sort_values(
        ["risk", BILL, "customerID"], ascending=[False, False, True]
    ).head(5)

    print("Which customers pay the most and are most at risk of leaving?")
    print("  For a limited outreach budget, start with these five customers.")
    print("  They have the highest estimated risk among customers still on file")
    print(f"  whose monthly bills are in the top quarter (${cutoff:,.2f} or more).")
    for customer_id, bill, risk in shortlist[["customerID", BILL, "risk"]].itertuples(
        index=False, name=None
    ):
        print(f"  {customer_id} | ${bill:,.2f}/month | {risk:.0%} estimated churn risk")

    # No signup details were supplied, so use an illustrative first-month profile.
    example = pd.DataFrame([{
        "contract": "Month_to_month",
        "internetService": "Fiber_optic",
        "paymentMethod": "Electronic_check",
        "techSupport": "No",
        "onlineSecurity": "No",
        "tenure": 1,
        BILL: 80.0,
    }], columns=FEATURES)
    model.fit(features, left)
    risk = model.predict_proba(example)[0, 1]
    print("\nHow likely is a new customer to leave in the next year?")
    print("  Example signup at one month: $80/month, month-to-month fiber,")
    print("  electronic check, no tech support or online security.")
    print(f"  The model estimates {risk:.0%} for the churn outcome recorded in this dataset.")
    print("  The data lacks 12 months of follow-up from signup, so a next-year")
    print("  probability cannot be estimated from these records.")


if __name__ == "__main__":
    main()
