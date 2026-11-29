"""Describe fiber churn and estimate the adjusted association with payment method."""

import pandas as pd
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_03_certify import compare
from demo_telco_01_remember import DATA, display


def describe_fiber(customers):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    left = fiber["churn"].eq("Yes")
    traits = {
        "Month-to-month contract": fiber["contract"].eq("Month_to_month"),
        "No tech support": fiber["techSupport"].eq("No"),
        "No online security": fiber["onlineSecurity"].eq("No"),
        "Pays by electronic check": fiber["paymentMethod"].eq("Electronic_check"),
    }
    indicators = pd.DataFrame(traits).astype(float)
    tenure = pd.to_numeric(fiber["tenure"], errors="coerce")

    print("What do fiber customers who left tend to have in common?")
    print(f"  {left.sum():,} of {len(fiber):,} fiber customers left ({left.mean():.1%}).")
    print("  Fiber customers who left compared with fiber customers who stayed (in that order).")
    print(f"  Median time as a customer was {tenure[left].median():g} months versus "
          f"{tenure[~left].median():g} months.")
    compare(indicators[left], indicators[~left], list(traits), rates=True)


def assess_payment(customers):
    payment = "paymentMethod"
    fields = [name for name in customers
              if name not in {"customerID", "churn"} and not name.endswith("X")]
    features = customers[fields].copy()
    for name in fields:
        if name[0].isupper():
            features[name] = pd.to_numeric(features[name], errors="coerce")
        else:
            features[name] = features[name].astype(object)
    left = customers["churn"].eq("Yes")
    preprocessing = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include="number")),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore")),
         make_column_selector(dtype_include=object)),
    )
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    with_payment, without_payment = [
        -cross_val_score(model, inputs, left, cv=folds, scoring="neg_log_loss")
        for inputs in (features, features.drop(columns=payment))
    ]
    model.fit(features, left)
    rates = {
        method: model.predict_proba(features.assign(**{payment: method}))[:, 1].mean()
        for method in sorted(features[payment].dropna().unique())
    }

    print("\nDoes payment method matter after accounting for the other recorded details?")
    print("  Across all customers, payment method was associated with churn after adjustment.")
    print("  Estimated share leaving if each payment method is applied to the same mix")
    print("  of customers, keeping their other recorded details fixed in the model.")
    for method, rate in sorted(rates.items(), key=lambda item: -item[1]):
        print(f"    {display(method).capitalize()} — {rate:.1%}")
    gap = 100 * (max(rates.values()) - min(rates.values()))
    improved = (with_payment < without_payment).sum()
    print(f"  The highest and lowest estimates were {gap:.1f} percentage points apart.")
    print(f"  Including payment method improved probability predictions in {improved} of "
          f"{folds.n_splits} held-out groups (average prediction error "
          f"{with_payment.mean():.4f} with payment method, "
          f"{without_payment.mean():.4f} without, lower is better).")
    print("  These records can show an association. A randomized trial would be needed")
    print("  to tell whether encouraging customers to switch payment methods reduces churn.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    describe_fiber(customers)
    assess_payment(customers)


if __name__ == "__main__":
    main()
