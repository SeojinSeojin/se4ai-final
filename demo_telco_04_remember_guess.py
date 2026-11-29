"""Prioritize high-bill accounts and illustrate churn scoring at signup."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_telco_01_remember import DATA, display
from demo_telco_02_remember import MONTHLY_BILL


# Use plan and billing details that are available at signup.
PLAN_FIELDS = ["contract", "internetService", "techSupport", "paymentMethod"]
EXAMPLE = {
    "contract": "Month_to_month",
    "internetService": "Fiber_optic",
    "techSupport": "No",
    "paymentMethod": "Electronic_check",
    MONTHLY_BILL: 90.0,
}


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    left = customers["churn"].eq("Yes")
    features = customers[[*PLAN_FIELDS, MONTHLY_BILL]]
    preprocessing = ColumnTransformer([
        ("plan", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(handle_unknown="ignore")), PLAN_FIELDS),
        ("bill", make_pipeline(SimpleImputer(strategy="median"),
                               StandardScaler()), [MONTHLY_BILL]),
    ])
    model = make_pipeline(preprocessing, LogisticRegression())
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    customers["risk"] = cross_val_predict(
        model, features, left, cv=folds, method="predict_proba"
    )[:, 1]

    active = customers.loc[~left]
    cutoff = active[MONTHLY_BILL].quantile(0.75)
    candidates = active.loc[active[MONTHLY_BILL].ge(cutoff)]
    ranked = candidates.sort_values(["risk", MONTHLY_BILL], ascending=False)

    print("Which high-paying customers should John contact first?")
    print(f"Among customers who were still with us in the snapshot, start with these "
          f"five from the highest-billing quarter (at least ${cutoff:,.2f}/month).")
    print("Ordered by estimated churn risk, with the higher monthly bill breaking ties.")
    for _, customer in ranked.head(5).iterrows():
        print(f"  {customer['customerID']} | ${customer[MONTHLY_BILL]:,.2f}/month"
              f" | {customer['risk']:.1%} snapshot churn score")

    model.fit(features, left)
    probability = model.predict_proba(pd.DataFrame([EXAMPLE]))[0, 1]
    print("\nHow likely is a new customer to leave in the next year?")
    print(f"Example signup: ${EXAMPLE[MONTHLY_BILL]:,.2f}/month, "
          f"{display(EXAMPLE['contract']).replace(' ', '-')} contract, "
          f"{display(EXAMPLE['internetService']).lower()} internet, no tech support, "
          f"paying by {display(EXAMPLE['paymentMethod']).lower()}.")
    print(f"  Estimated snapshot churn score: {probability:.1%}, "
          f"versus {left.mean():.1%} observed churn overall.")
    print("  The file records who left but gives no dated 12-month follow-up from "
          "signup. A next-year probability cannot be estimated reliably from it.")


if __name__ == "__main__":
    main()
