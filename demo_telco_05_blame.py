"""Describe fiber churn and compare payment methods after adjustment."""

import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_05_blame import show_pattern
from demo_telco_01_remember import SERVICES, TELCO_DATA


def fiber_profile(customers):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    left = fiber["churn"].eq("Yes")
    leavers, stayers = fiber.loc[left], fiber.loc[~left]
    print("What do fiber customers who left tend to have in common?")
    print(f"  {left.sum():,} of {len(fiber):,} fiber customers left ({left.mean():.1%}).")
    print("  Compared with fiber customers who stayed, those who left had:")
    print(f"    {leavers['tenure'].median():g} months with us at the median, "
          f"versus {stayers['tenure'].median():g} months.")
    for column, value, label in [
        ("contract", "Month_to_month", "Month-to-month contracts"),
        ("onlineSecurity", "No", f"No {SERVICES['onlineSecurity'].lower()}"),
        ("techSupport", "No", f"No {SERVICES['techSupport'].lower()}"),
    ]:
        left_values = leavers[column].dropna()
        stayed_values = stayers[column].dropna()
        print(f"    {label} ({left_values.eq(value).mean():.1%} versus "
              f"{stayed_values.eq(value).mean():.1%}).")
    show_pattern(fiber.assign(left=left), "left", {"tenure": "time as a customer in months"}, "left")


def payment_comparison(customers):
    features = customers.drop(columns=["customerID", "churn"]).copy()
    # This header is lowercase, but its values measure elapsed months.
    features["tenure"] = pd.to_numeric(features["tenure"], errors="coerce")
    prepare = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include="number")),
        (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
    )
    model = make_pipeline(prepare, LogisticRegression(max_iter=1000))
    model.fit(features, customers["churn"].eq("Yes"))
    rates = {
        method: model.predict_proba(features.assign(paymentMethod=method))[:, 1].mean()
        for method in features["paymentMethod"].dropna().unique()
    }
    ranked = sorted(rates, key=rates.get, reverse=True)

    print("\nDoes payment method influence churn after accounting for other customer details?")
    print("  Payment method is associated with churn after adjustment. The model gives")
    print("  each method to the same mix of accounts, keeping every other recorded")
    print("  customer detail fixed, then averages the estimated churn rates.")
    for method in ranked:
        print(f"    {method.replace('_', ' ').capitalize()} ({rates[method]:.1%}).")
    gap = 100 * (rates[ranked[0]] - rates[ranked[-1]])
    print(f"  The highest and lowest estimates differ by {gap:.1f} percentage points.")
    print("  These records cannot establish whether switching payment methods would reduce churn.")


def main():
    customers = load_customers(TELCO_DATA)
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    fiber_profile(customers)
    payment_comparison(customers)


if __name__ == "__main__":
    main()
