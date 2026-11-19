"""Describe fiber churn and estimate differences by payment method."""

import pandas as pd
from scipy.stats import chi2
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_05_blame import describe
from demo_telco_01_remember import DATA, readable
from demo_telco_04_remember_guess import BILL

PAYMENT = "paymentMethod"
PROFILE = {
    "contract": ("Month_to_month", "Month-to-month contract"),
    PAYMENT: ("Electronic_check", "Pays by electronic check"),
    "techSupport": ("No", "No tech support"),
    "onlineSecurity": ("No", "No online security"),
    "onlineBackup": ("No", "No online backup"),
}


def print_fiber(customers):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    left = fiber["churn"].eq("Yes")
    print("What do fiber customers who leave tend to have in common?")
    print(f"  {left.sum():,} of {len(fiber):,} fiber customers left ({left.mean():.1%}).")
    profile = fiber[["tenure", BILL]].apply(pd.to_numeric, errors="coerce")
    labels = {"tenure": "Time as a customer (months)", BILL: "Monthly bill (dollars)"}
    for column, (value, label) in PROFILE.items():
        profile[column] = fiber[column].astype("string").eq(value).to_numpy(
            dtype=float, na_value=float("nan")
        ) * 100
        labels[column] = f"{label} (percent)"
    describe(profile, left, labels, ("fiber customer who left", "fiber customer who stayed"))


def fit_churn(features, left):
    numeric = [column for column in features if column[0].isupper()]
    symbolic = features.columns.difference(numeric).tolist()
    preprocessing = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (OneHotEncoder(handle_unknown="ignore"), symbolic),
    )
    model = make_pipeline(preprocessing, LogisticRegression(penalty=None, max_iter=3000))
    return model.fit(features, left)


def print_payment(customers):
    print("\nDoes payment method matter after accounting for other customer details?")
    known = customers.dropna(subset=[PAYMENT])
    left = known["churn"].eq("Yes")
    features = known.drop(columns=["customerID", "churn"]).loc[
        :, lambda frame: ~frame.columns.str.endswith("X")
    ].copy()
    for column in features:
        if column[0].isupper():
            features[column] = pd.to_numeric(features[column], errors="coerce")
        else:
            features[column] = features[column].fillna("Unknown").astype(str)

    model = fit_churn(features, left)
    controls = features.drop(columns=PAYMENT)
    baseline = fit_churn(controls, left)
    methods = sorted(features[PAYMENT].unique())
    # The nested models differ by one coefficient per non-reference payment method.
    loss_full = log_loss(left, model.predict_proba(features), normalize=False)
    loss_baseline = log_loss(left, baseline.predict_proba(controls), normalize=False)
    p_value = chi2.sf(2 * (loss_baseline - loss_full), len(methods) - 1)
    if p_value < 0.05:
        print("  Yes. Payment method was associated with churn after adjustment.")
    else:
        print("  The model did not find clear evidence of a difference after adjustment.")
    print(f"  The model comparison gives p = {p_value:.2g} across {len(known):,} customers.")
    print("  Estimated churn if the model uses each method for the same mix of customers")
    print("  while holding all other recorded customer details fixed.")
    for method in methods:
        rate = model.predict_proba(features.assign(**{PAYMENT: method}))[:, 1].mean()
        print(f"    {readable(method).capitalize()}  {rate:.1%}")
    print("  These records cannot tell us whether switching payment methods would reduce churn.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    print_fiber(customers)
    print_payment(customers)


if __name__ == "__main__":
    main()
