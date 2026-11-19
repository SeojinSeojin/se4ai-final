"""Describe fiber churn and estimate the adjusted payment-method association."""

from pathlib import Path

import pandas as pd
from scipy.stats import chi2
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
TARGET = "churn"
REFERENCE = "Bank_transfer_(automatic)"


def load_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?", " "])
    # The file's ID has no MOOT ignore suffix but only identifies the row.
    customers = customers.drop(
        columns=[name for name in customers if name.endswith("X") or name == "customerID"]
    )
    for name in customers:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    return customers.loc[customers[TARGET].isin(["Yes", "No"])].copy()


def describe_fiber(fiber):
    left = fiber.loc[fiber[TARGET].eq("Yes")]
    stayed = fiber.loc[fiber[TARGET].eq("No")]
    print("1. What do fiber customers who leave tend to have in common?")
    print(f"   {len(left):,} of {len(fiber):,} fiber customers left ({len(left) / len(fiber):.1%}).")
    profiles = [
        ("contract", "Month_to_month", "Had a month-to-month contract"),
        ("onlineSecurity", "No", "Had no online security service"),
        ("techSupport", "No", "Had no tech support service"),
        (PAYMENT, "Electronic_check", "Paid by electronic check"),
    ]
    for column, value, label in profiles:
        left_share = left[column].dropna().eq(value).mean()
        stayed_share = stayed[column].dropna().eq(value).mean()
        print(f"   {label}: {left_share:.0%} of those who left vs. {stayed_share:.0%} of those who stayed.")
    left_months = pd.to_numeric(left["tenure"], errors="coerce").median()
    stayed_months = pd.to_numeric(stayed["tenure"], errors="coerce").median()
    print(f"   Median time as a customer: {left_months:g} months for those who left "
          f"vs. {stayed_months:g} months for those who stayed.")


def fit_churn(features, outcome):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", OneHotEncoder(drop="first", handle_unknown="ignore"), symbolic),
    ])
    model = make_pipeline(
        preprocess,
        LogisticRegression(penalty=None, max_iter=2000, tol=1e-8),
    )
    return model.fit(features, outcome)


def compare_payments(customers, label):
    outcome = customers[TARGET].eq("Yes").astype(int)
    features = customers.drop(columns=TARGET).copy()
    methods = sorted(features[PAYMENT].dropna().unique())
    for name in features:
        if not name[0].isupper():
            features[name] = features[name].fillna("Missing")

    # Compare nested models on identical rows, with payment as the only added field.
    controls = features.drop(columns=PAYMENT)
    full = fit_churn(features, outcome)
    reduced = fit_churn(controls, outcome)
    full_loss = log_loss(outcome, full.predict_proba(features), normalize=False)
    reduced_loss = log_loss(outcome, reduced.predict_proba(controls), normalize=False)
    extra_parameters = features[PAYMENT].nunique() - 1
    p_value = chi2.sf(max(0, 2 * (reduced_loss - full_loss)), extra_parameters)

    # Average predictions over the same customers under each payment method.
    rates = {
        method: full.predict_proba(features.assign(**{PAYMENT: method}))[:, 1].mean()
        for method in methods
    }
    print(f"   {label} ({len(features):,} customers)")
    evidence = "There is evidence" if p_value < 0.05 else "There is no clear evidence"
    print(f"     {evidence} of a payment-method association after adjustment "
          f"(overall test p = {p_value:.2g}).")
    for method, rate in sorted(rates.items(), key=lambda item: -item[1]):
        print(f"     {method.replace('_', ' ')}: {rate:.1%} estimated churn")
    if REFERENCE in rates and "Electronic_check" in rates:
        gap = 100 * (rates["Electronic_check"] - rates[REFERENCE])
        print(f"     Electronic check minus automatic bank transfer: {gap:+.1f} percentage points.")


def main():
    customers = load_customers()
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    describe_fiber(fiber)
    print("\n2. Does payment method still matter after accounting for other customer differences?")
    compare_payments(customers, "All customers")
    compare_payments(fiber, "Fiber customers")
    print("   The model compares each payment method using the same mix of customers, "
          "accounting for recorded differences such as tenure, contract, services, and charges.")
    print("   These records cannot tell us whether switching how a customer pays would change "
          "their chance of leaving.")


if __name__ == "__main__":
    main()
