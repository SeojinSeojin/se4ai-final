"""Describe fiber churn and estimate the adjusted association with payment method."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers


def describe_fiber(customers):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    left = fiber["churn"].eq("Yes")
    print("What do fiber customers who leave have in common?")
    print(f"{left.sum():,} of {len(fiber):,} fiber customers left ({left.mean():.1%}).")
    print("Among fiber customers who left versus those who stayed:")
    for column, value, label in [
        ("contract", "Month_to_month", "Had a month-to-month contract"),
        ("onlineSecurity", "No", "Had no online security add-on"),
        ("techSupport", "No", "Had no tech support add-on"),
        ("paymentMethod", "Electronic_check", "Paid by electronic check"),
    ]:
        matches = fiber[column].eq(value)
        known = fiber[column].notna()
        print(f"- {label}: {matches[left & known].mean():.0%} vs. "
              f"{matches[~left & known].mean():.0%}.")
    tenure = fiber["tenure"]
    print(f"- Time as a customer: {tenure[left].median():g} vs. "
          f"{tenure[~left].median():g} months (median).")


def churn_model(features, numeric):
    categorical = features.columns.difference(numeric).tolist()
    return make_pipeline(
        ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]),
        LogisticRegression(max_iter=1000),
    )


def compare_payments(customers, numeric):
    features = customers.drop(columns=["customerID", "churn"])
    left = customers["churn"].eq("Yes")
    payment = "paymentMethod"
    controls = features.drop(columns=payment)
    model = churn_model(features, numeric)
    losses = [
        -cross_val_score(estimator, data, left, cv=5, scoring="neg_log_loss").mean()
        for estimator, data in [(churn_model(controls, numeric), controls), (model, features)]
    ]

    print("\nDoes payment method matter after accounting for other recorded factors?")
    model.fit(features, left)
    rates = {}
    for method in sorted(features[payment].dropna().unique()):
        # Predict for the same set of profiles under each payment method.
        profiles = features.assign(**{payment: method})
        rates[method] = model.predict_proba(profiles)[:, 1].mean()
    print("Estimated churn rates using the same mix of customer profiles for each method:")
    for method, rate in sorted(rates.items(), key=lambda item: item[1], reverse=True):
        print(f"- {method.replace('_', ' ').capitalize()}: {rate:.1%}.")

    highest = max(rates, key=rates.get)
    lowest = min(rates, key=rates.get)
    gap = 100 * (rates[highest] - rates[lowest])
    print(f"{highest.replace('_', ' ').capitalize()} had the highest adjusted rate, "
          f"{gap:.1f} percentage points above {lowest.replace('_', ' ')}.")
    change = 1 - losses[1] / losses[0]
    direction = "lower" if change >= 0 else "higher"
    print(f"With payment method included, churn prediction error was {abs(change):.1%} "
          f"{direction} on held-out customers (measured by log loss).")
    print("The records show an association. They cannot tell us whether switching "
          "a customer's payment method would make them more likely to stay.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # Tenure is recorded in months even though its header starts lowercase.
    numeric = [column for column in customers if column[0].isupper()] + ["tenure"]
    customers[numeric] = customers[numeric].apply(pd.to_numeric, errors="coerce")
    describe_fiber(customers)
    compare_payments(customers, numeric)


if __name__ == "__main__":
    main()
