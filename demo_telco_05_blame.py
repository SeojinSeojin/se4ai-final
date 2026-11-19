"""Describe fiber churn and estimate the adjusted association with payment method."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
PAYMENT_NAMES = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}


def describe_fiber(customers):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    left = fiber["churn"].eq("Yes")
    first_year = pd.to_numeric(fiber["tenure"], errors="coerce").le(12)
    month_to_month = fiber["contract"].eq("Month_to_month")
    print("1. What do fiber customers who leave tend to have in common?")
    print(f"{left.sum():,} of {len(fiber):,} fiber customers left ({left.mean():.1%}).")
    print("Share with each trait among fiber customers who left versus those who stayed:")
    traits = {
        "Month-to-month contract": month_to_month,
        "No online security": fiber["onlineSecurity"].eq("No"),
        "No tech support": fiber["techSupport"].eq("No"),
        "Electronic check": fiber[PAYMENT].eq("Electronic_check"),
        "First year of service": first_year,
        "Both month-to-month and in their first year": month_to_month & first_year,
    }
    for label, has_trait in traits.items():
        print(f"  {label}: {has_trait[left].mean():.1%} of those who left vs "
              f"{has_trait[~left].mean():.1%} of those who stayed")
    segment = traits["Both month-to-month and in their first year"]
    print(f"Within that first-year, month-to-month group, {left[segment].mean():.1%} "
          f"left ({left[segment].sum():,} of {segment.sum():,}).")


def churn_model(columns):
    numeric = [name for name in columns if name[0].isupper()]
    symbolic = [name for name in columns if name[0].islower()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    return make_pipeline(preprocess, LogisticRegression(max_iter=2000))


def compare_payments(customers):
    # The unique customer ID is an identifier even though its header lacks an X.
    features = customers.drop(columns=["customerID", "churn"])
    features = features.loc[:, ~features.columns.str.endswith("X")].copy()
    for name in features:
        if name[0].isupper():
            features[name] = pd.to_numeric(features[name], errors="coerce")
        else:
            features[name] = features[name].fillna("Missing")
    target = customers["churn"].eq("Yes")
    without_payment = features.drop(columns=PAYMENT)
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    predicted_totals = dict.fromkeys(PAYMENT_NAMES, 0.0)
    loss_with = loss_without = 0.0

    for train, test in splits.split(features, target):
        train_y, test_y = target.iloc[train], target.iloc[test]
        test_features = features.iloc[test]
        full = churn_model(features.columns).fit(features.iloc[train], train_y)
        reduced = churn_model(without_payment.columns).fit(without_payment.iloc[train], train_y)
        loss_with += log_loss(test_y, full.predict_proba(test_features), normalize=False)
        loss_without += log_loss(
            test_y, reduced.predict_proba(without_payment.iloc[test]), normalize=False
        )
        for method in predicted_totals:
            same_customers = test_features.assign(**{PAYMENT: method})
            predicted_totals[method] += full.predict_proba(same_customers)[:, 1].sum()

    adjusted = {method: total / len(target) for method, total in predicted_totals.items()}
    low = min(adjusted, key=adjusted.get)
    high = max(adjusted, key=adjusted.get)
    print("\n2. Does payment method matter after accounting for other customer details?")
    print("Across all customers, the model gives different churn estimates when we give "
          "the same customers each payment method and keep their other recorded details fixed.")
    print("Payment method                         Observed churn   Adjusted estimate")
    for method, label in PAYMENT_NAMES.items():
        observed = target[features[PAYMENT].eq(method)].mean()
        print(f"  {label:35} {observed:>10.1%} {adjusted[method]:>18.1%}")
    difference = 100 * (adjusted[high] - adjusted[low])
    print(f"The adjusted gap between {PAYMENT_NAMES[high].lower()} and "
          f"{PAYMENT_NAMES[low].lower()} is {difference:.1f} percentage points.")
    improvement = 100 * (loss_without - loss_with) / loss_without
    direction = "reduced" if improvement >= 0 else "increased"
    print(f"On customers held out of training, including payment method {direction} "
          f"prediction error by {abs(improvement):.1f}% "
          f"(log loss from {loss_without / len(target):.3f} to {loss_with / len(target):.3f}, "
          "lower is better).")
    print("Payment method can help flag risk. These records cannot establish whether "
          "switching payment methods would keep a customer.")


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    describe_fiber(customers)
    compare_payments(customers)


if __name__ == "__main__":
    main()
