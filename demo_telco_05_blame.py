"""Describe fiber churn and estimate the adjusted payment-method association."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"


def matches(values, label):
    return values.eq(label).where(values.notna())


def describe_fiber(customers):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    left = fiber["churn"].eq("Yes")
    months = pd.to_numeric(fiber["tenure"], errors="coerce")

    traits = [
        ("Month-to-month contract", matches(fiber["contract"], "Month_to_month")),
        ("Customer for 12 months or less", months.le(12).where(months.notna())),
        ("No online security", matches(fiber["onlineSecurity"], "No")),
        ("No tech support", matches(fiber["techSupport"], "No")),
        ("No online backup", matches(fiber["onlineBackup"], "No")),
        ("Paperless billing", matches(fiber["paperlessBilling"], "Yes")),
        ("Pays by electronic check", matches(fiber[PAYMENT], "Electronic_check")),
    ]

    print("1. What do fiber customers who leave tend to have in common?")
    print(f"   {left.sum():,} of {len(fiber):,} fiber customers left ({left.mean():.1%}).")
    print("   Share with each trait among fiber customers with known values")
    print(f"   {'Trait':34} {'Left':>8} {'Stayed':>8}")
    comparisons = [
        (label, trait[left].mean(), trait[~left].mean()) for label, trait in traits
    ]
    for label, leavers, stayers in sorted(
        comparisons, key=lambda row: row[1] - row[2], reverse=True
    ):
        print(f"   {label:34} {leavers:8.1%} {stayers:8.1%}")
    print("   These are observed patterns. The same customer can have several traits.")


def churn_model(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name not in numeric]
    preprocessor = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    return make_pipeline(preprocessor, LogisticRegression(max_iter=1000))


def compare_payment(customers):
    # The identifier is unique to each customer and has no meaning as a predictor.
    features = customers.drop(columns=["customerID", "churn"])
    left = customers["churn"].eq("Yes")
    without_payment = features.drop(columns=PAYMENT)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(features, left))
    full_model = churn_model(features)
    baseline_scores = cross_val_score(
        churn_model(without_payment), without_payment, left, cv=folds, scoring="neg_log_loss"
    )
    full_scores = cross_val_score(
        full_model, features, left, cv=folds, scoring="neg_log_loss"
    )
    full_model.fit(features, left)

    print("\n2. Does payment method matter after accounting for other recorded factors?")
    print("   The model compares payment methods for the same mix of customers,")
    print("   keeping contract, tenure, services, charges and other recorded traits fixed.")
    print(f"   {'Payment method':30} {'Observed':>10} {'Adjusted':>10}")

    adjusted = {}
    for method in sorted(features[PAYMENT].dropna().unique()):
        observed = left[features[PAYMENT].eq(method)].mean()
        # Change only payment method, predict every customer's risk, and average.
        adjusted[method] = full_model.predict_proba(features.assign(paymentMethod=method))[:, 1].mean()
        label = method.replace("_", " ").capitalize()
        print(f"   {label:30} {observed:10.1%} {adjusted[method]:10.1%}")

    highest = max(adjusted, key=adjusted.get)
    lowest = min(adjusted, key=adjusted.get)
    gap = 100 * (adjusted[highest] - adjusted[lowest])
    print(f"   {highest.replace('_', ' ').capitalize()} had the highest adjusted churn,")
    print(f"   {gap:.1f} percentage points above {lowest.replace('_', ' ')}.")
    improved = (full_scores > baseline_scores).sum()
    print(f"   Adding payment method improved predictions in {improved} of {len(folds)}")
    print(f"   held-out groups (average log loss {-baseline_scores.mean():.4f} without")
    print(f"   payment method and {-full_scores.mean():.4f} with it, where lower is better).")
    print("   This is an association. The data cannot tell us whether switching")
    print("   how a customer pays would make them more likely to stay.")


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.drop(columns=[name for name in customers if name.endswith("X")])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    for name in customers:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="coerce")

    describe_fiber(customers)
    compare_payment(customers)


if __name__ == "__main__":
    main()
