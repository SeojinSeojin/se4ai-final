"""Rank high-bill accounts for outreach and score an example new signup."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_telco_01_remember import DATA, readable
from demo_telco_02_remember import MONTHLY


NUMERIC = ["tenure", MONTHLY]
CATEGORICAL = ["contract", "internetService", "techSupport", "onlineSecurity"]
FEATURES = NUMERIC + CATEGORICAL


def main():
    customers = pd.read_csv(
        DATA, usecols=["customerID", "churn", *FEATURES], na_values="?"
    )
    # Tenure represents months even though its header starts with lowercase.
    customers[NUMERIC] = customers[NUMERIC].apply(pd.to_numeric, errors="coerce")
    known = customers["churn"].isin(["Yes", "No"])
    model = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ),
        LogisticRegression(),
    )
    model.fit(customers.loc[known, FEATURES], customers.loc[known, "churn"].eq("Yes"))

    active = customers.loc[customers["churn"].eq("No")].dropna(subset=[MONTHLY])
    cutoff = active[MONTHLY].quantile(0.75)
    high_bill = active.loc[active[MONTHLY].ge(cutoff)].copy()
    high_bill["risk"] = model.predict_proba(high_bill[FEATURES])[:, 1]
    shortlist = high_bill.sort_values(["risk", MONTHLY], ascending=False).head(10)

    print("1. Which high-paying customers should we contact first?")
    print(f"Among customers still with us in these records, the highest-paying quarter "
          f"starts at ${cutoff:,.2f}/month. Here are the 10 with the highest modeled "
          "churn risk in that group.")
    for _, row in shortlist.iterrows():
        print(f"  {row['customerID']} — ${row[MONTHLY]:,.2f}/month — {row['risk']:.0%} churn score")
    print("Use the scores to prioritize outreach. They reflect patterns in the recorded "
          "churn labels.")

    signup = pd.DataFrame([{
        "tenure": 0, MONTHLY: 85.0, "contract": "Month_to_month",
        "internetService": "Fiber_optic", "techSupport": "No", "onlineSecurity": "No",
    }], columns=FEATURES)
    chance = model.predict_proba(signup)[:, 1].item()
    print("\n2. How likely is a new customer to leave in the next year?")
    print("Example signup (no specific profile was supplied) — "
          f"${signup.at[0, MONTHLY]:.2f}/month, "
          f"{readable(signup.at[0, 'contract']).lower()}, "
          f"{readable(signup.at[0, 'internetService']).lower()}, "
          "no tech support or online security, just signed up.")
    print(f"The model gives this signup a {chance:.0%} churn score based on these records.")
    print("A 12-month probability is unavailable from this file. It has no dated "
          "follow-up showing who left within a year of signing up.")


if __name__ == "__main__":
    main()
