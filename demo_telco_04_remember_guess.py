"""Find high-bill retention prospects and score an example new customer."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers


def show_retention_shortlist(customers, left, risk):
    print("Which high-paying customers should we contact first?")
    active = customers.loc[~left].dropna(subset=["MonthlyCharges"])
    cutoff = active["MonthlyCharges"].quantile(0.75)
    shortlist = active.loc[active["MonthlyCharges"].ge(cutoff)].assign(risk=risk)
    shortlist = shortlist.sort_values(["risk", "MonthlyCharges"], ascending=False).head(10)
    print(f"Start with these 10 customers in the highest-billing quarter of accounts "
          f"marked as staying (${cutoff:,.2f} a month and up). The highest estimated "
          "churn risk comes first, with larger bills breaking ties.")
    for line, customer in shortlist.iterrows():
        customer_id = customer["customerID"]
        if pd.isna(customer_id):
            customer_id = f"CSV line {line}"
        print(f"- {customer_id} pays ${customer['MonthlyCharges']:,.2f} a month "
              f"and has a {customer['risk']:.0%} estimated churn score.")
    print("Check that the accounts are still active before reaching out.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # The header treats tenure as symbolic, but its values are months.
    numeric = ["tenure", "MonthlyCharges"]
    categorical = ["contract", "internetService"]
    customers[numeric] = customers[numeric].apply(pd.to_numeric, errors="coerce")
    features = customers[numeric + categorical]
    left = customers["churn"].eq("Yes")
    model = make_pipeline(
        ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("plans", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]),
        LogisticRegression(),
    )
    # Score each existing customer with a model trained on other records.
    risk = pd.Series(cross_val_predict(model, features, left, cv=5,
                                      method="predict_proba")[:, 1], index=customers.index)
    show_retention_shortlist(customers, left, risk)

    print("\nHow likely is a new customer to leave in the next year?")
    example = pd.DataFrame([{
        "tenure": 1, "MonthlyCharges": 85.0,
        "contract": "Month_to_month", "internetService": "Fiber_optic",
    }])
    print("Example profile since none was supplied. This customer has been with us for one "
          "month and pays $85 a month for fiber internet on a month-to-month contract.")
    chance = model.fit(features, left).predict_proba(example)[0, 1]
    print(f"The model gives this customer a {chance:.0%} churn score based on how often "
          f"customers with similar profiles left. Overall, {left.mean():.0%} of customers left in the file.")
    print("The file has no dates or 12-month follow-up, so it cannot tell us this customer's "
          "chance of leaving in the next year.")


if __name__ == "__main__":
    main()
