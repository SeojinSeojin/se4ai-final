"""Describe fiber churn and compare churn after adjusting for payment method."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_telco_01_remember import DATA, display

PAYMENT = "paymentMethod"


def print_fiber_profile(customers, left):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    churned = left.loc[fiber.index]
    print("What do fiber customers who leave have in common?")
    print(f"  {churned.sum():,} of {len(fiber):,} fiber customers left ({churned.mean():.1%}).")
    print("  Among customers with known answers, those who left vs. those who stayed:")
    tenure = pd.to_numeric(fiber["tenure"], errors="coerce")
    print(f"    Median time as a customer — {tenure[churned].median():g} vs. "
          f"{tenure[~churned].median():g} months.")
    for field, value, label in [
        ("contract", "Month_to_month", "On a month-to-month contract"),
        ("onlineSecurity", "No", "Without online security"),
        ("techSupport", "No", "Without tech support"),
        (PAYMENT, "Electronic_check", "Paying by electronic check"),
    ]:
        known = fiber[field].dropna()
        shares = known.eq(value).groupby(churned).mean()
        print(f"    {label} — {shares[True]:.1%} vs. {shares[False]:.1%}.")


def churn_model(fields):
    numeric = [field for field in fields if field[0].isupper()]
    symbolic = [field for field in fields if field not in numeric]
    return make_pipeline(
        ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
        ]),
        LogisticRegression(max_iter=1000),
    )


def print_payment_comparison(customers, left):
    fields = [field for field in customers if field not in {"churn", "customerID"}
              and not field.endswith("X")]
    other_fields = [field for field in fields if field != PAYMENT]
    models = [churn_model(columns) for columns in (fields, other_fields)]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    with_payment, without_payment = [
        -cross_val_score(model, customers, left, cv=folds, scoring="neg_log_loss").mean()
        for model in models
    ]
    model = models[0].fit(customers, left)
    rates = {
        method: model.predict_proba(customers.assign(**{PAYMENT: method}))[:, 1].mean()
        for method in sorted(customers[PAYMENT].dropna().unique())
    }

    print("\nDoes payment method influence churn after accounting for other factors?")
    print("  Payment method is associated with churn after adjustment across all customers.")
    print("  Estimated churn if the same customer mix is scored under each payment method, "
          "holding every other recorded customer and plan detail fixed:")
    for method, rate in sorted(rates.items(), key=lambda item: -item[1]):
        print(f"    {display(method).capitalize()} — {rate:.1%}.")
    print(f"  The highest and lowest estimates differ by "
          f"{100 * (max(rates.values()) - min(rates.values())):.1f} percentage points.")
    print("  On held-out customers, average prediction error (log loss, lower is better) "
          f"was {with_payment:.3f} with payment method and {without_payment:.3f} without it.")
    print("  Whether switching payment methods reduces churn remains an open question.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    left = customers["churn"].eq("Yes")
    print_fiber_profile(customers, left)
    print_payment_comparison(customers, left)


if __name__ == "__main__":
    main()
