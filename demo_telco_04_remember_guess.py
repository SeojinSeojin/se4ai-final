"""Prioritize high-bill retention outreach and illustrate a new signup score."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers

BILL = "MonthlyCharges-"
NUMERIC = [BILL, "tenure"]
CATEGORICAL = ["contract", "internetService", "techSupport", "paymentMethod"]
FEATURES = NUMERIC + CATEGORICAL


def show_retention(customers):
    cutoff = customers[BILL].quantile(0.75)
    high_bills = customers.loc[customers[BILL].ge(cutoff)]
    print("Which high-paying customers should John contact first?")
    print(f"   High bills start at ${cutoff:,.2f}/month, the cutoff for the top quarter.")
    shortlist = high_bills.loc[high_bills["churn"].eq("No")].sort_values(
        ["risk", BILL], ascending=False
    ).head(10)
    print("   Start with these accounts recorded as staying, in order of estimated churn risk.")
    for _, customer in shortlist.iterrows():
        print(f"   {customer['customerID']} — ${customer[BILL]:,.2f}/month, "
              f"{customer['risk']:.1%} estimated churn chance")

    highest_risk = high_bills.nlargest(max(1, len(high_bills) // 10), "risk")
    print(f"   In the historical records, {highest_risk['churn'].eq('Yes').mean():.0%} "
          f"of the highest-risk tenth of high-bill customers left, versus "
          f"{high_bills['churn'].eq('Yes').mean():.0%} of all high-bill customers. "
          "Each score came from a model trained on other customers.")


def show_new_signup(model):
    example = pd.DataFrame([{
        BILL: 85.0, "tenure": 1, "contract": "Month_to_month",
        "internetService": "Fiber_optic", "techSupport": "No",
        "paymentMethod": "Electronic_check",
    }])
    risk = model.predict_proba(example[FEATURES])[0, 1]
    print("\nHow likely is a new customer to leave in the next year?")
    print("   Example signup in their first month, since no profile was supplied. "
          "They pay $85/month for fiber on a month-to-month contract, "
          "have no tech support, and pay by electronic check.")
    print(f"   Estimated chance of churn as recorded in the file is {risk:.0%}.")
    print("   The file has no dated 12-month follow-up, so a next-year probability "
          "cannot be estimated from these records. Use this score as a guide to relative risk.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # Tenure is stored as a symbolic column, but its values measure months.
    customers[NUMERIC] = customers[NUMERIC].apply(pd.to_numeric, errors="coerce")
    preparation = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    )
    model = make_pipeline(preparation, LogisticRegression(max_iter=1000))
    target = customers["churn"].eq("Yes")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    customers["risk"] = cross_val_predict(
        model, customers[FEATURES], target, cv=folds, method="predict_proba"
    )[:, 1]
    show_retention(customers)
    show_new_signup(model.fit(customers[FEATURES], target))


if __name__ == "__main__":
    main()
