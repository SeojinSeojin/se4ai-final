"""Describe fiber churn and compare payment methods after adjustment."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers
from demo_telco_04_remember_guess import BILL

PAYMENT = "paymentMethod"


def show_fiber(customers):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    left = fiber["churn"].eq("Yes")
    print("1. What do fiber customers who leave have in common?")
    print(f"   {left.sum():,} of {len(fiber):,} fiber customers left ({left.mean():.1%}).")
    print("   Among fiber customers who left compared with those who stayed:")
    tenure = fiber.groupby(left)["tenure"].median()
    print(f"   - Median time with the company was {tenure[True]:g} vs {tenure[False]:g} months.")
    month_to_month = fiber["contract"].eq("Month_to_month")
    no_support = fiber["techSupport"].eq("No")
    for label, indicator in [
        ("Had a month-to-month contract", month_to_month),
        ("Had no tech support", no_support),
        ("Had both of those traits", month_to_month & no_support),
        ("Paid by electronic check", fiber[PAYMENT].eq("Electronic_check")),
    ]:
        shares = indicator.groupby(left).mean()
        print(f"   - {label} — {shares[True]:.1%} vs {shares[False]:.1%}.")


def churn_model(features):
    # Tenure measures months even though the CSV header marks it as symbolic.
    numeric = [name for name in features if name[0].isupper() or name == "tenure"]
    symbolic = features.columns.difference(numeric)
    preparation = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (make_pipeline(SimpleImputer(strategy="constant", fill_value="Unknown"),
                       OneHotEncoder(handle_unknown="ignore")), symbolic),
    )
    return make_pipeline(preparation, LogisticRegression(max_iter=1000))


def show_payment(customers):
    features = customers.drop(columns=["churn", "customerID", "csv_line"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    target = customers["churn"].eq("Yes")
    controls = features.drop(columns=PAYMENT)
    model = churn_model(features)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    full = -cross_val_score(model, features, target, cv=folds, scoring="neg_log_loss")
    reduced = -cross_val_score(churn_model(controls), controls, target,
                               cv=folds, scoring="neg_log_loss")

    model.fit(features, target)
    estimates = {
        method: model.predict_proba(features.assign(paymentMethod=method))[:, 1].mean()
        for method in sorted(features[PAYMENT].dropna().unique())
    }
    highest = max(estimates, key=estimates.get).replace("_", " ").lower()
    print("\n2. Does payment method matter after accounting for other customer details?")
    print(f"   Payment method was associated with churn after adjustment. "
          f"Customers paying by {highest} had the highest estimated churn.")
    print("   The model compares each payment method across the same mix of customers, "
          "holding all other recorded customer details fixed.")
    for method, rate in sorted(estimates.items(), key=lambda pair: -pair[1]):
        print(f"   - {method.replace('_', ' ')} — {rate:.1%} adjusted churn")
    print(f"   Payment method improved predictions only slightly on held-out customers. "
          f"Prediction error went "
          f"from {reduced.mean():.3f} to {full.mean():.3f} (lower is better).")
    print("   These records show an association. Whether switching payment methods "
          "would reduce churn remains untested.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    numeric = ["tenure", BILL, "TotalCharges-", "SeniorCitizen"]
    customers[numeric] = customers[numeric].apply(pd.to_numeric, errors="coerce")
    show_fiber(customers)
    show_payment(customers)


if __name__ == "__main__":
    main()
