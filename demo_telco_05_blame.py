"""Describe fiber churn and compare payment methods at the same account mix."""

import pandas as pd
from scipy.stats import chi2
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_05_blame import describe_group
from demo_telco_01_remember import GROUPS


PAYMENT = "paymentMethod"


def report_fiber(customers):
    fiber = customers.loc[customers["internetService"].eq(GROUPS["internetService"][0])]
    left = fiber["churn"].eq("Yes")
    tenure = pd.to_numeric(fiber["tenure"], errors="coerce")
    print("What do fiber customers who leave tend to have in common?")
    print(f"  {left.sum():,} of {len(fiber):,} fiber customers left ({left.mean():.1%}).")
    print(f"  Median time with us was {tenure[left].median():g} months for those who "
          f"left and {tenure[~left].median():g} months for those who stayed.")
    for column in ("contract", PAYMENT, "techSupport", "onlineSecurity"):
        value, yes, no = GROUPS[column]
        if column in ("techSupport", "onlineSecurity"):
            value, yes = "No", no
        recorded = fiber[column].notna()
        matches = fiber[column].eq(value)
        print(f"  {yes.capitalize()}: {matches[left & recorded].mean():.0%} of those who "
              f"left vs. {matches[~left & recorded].mean():.0%} of those who stayed "
              "with an answer on file.")

    known_contract = fiber["contract"].notna()
    profile = pd.DataFrame({
        "full_year": tenure.ge(12).where(tenure.notna()),
        "fixed_term": fiber["contract"].isin(["One_year", "Two_year"]),
    }).loc[known_contract]
    describe_group(profile, left.loc[known_contract], {
        "full_year": "full year with us", "fixed_term": "fixed-term contract",
    }, "left")


def fit_churn(features, left):
    numeric = [column for column in features if column[0].isupper()]
    symbolic = features.columns.difference(numeric).tolist()
    model = make_pipeline(
        ColumnTransformer([
            ("numeric", StandardScaler(), numeric),
            ("symbolic", OneHotEncoder(drop="first"), symbolic),
        ]),
        LogisticRegression(penalty=None, max_iter=2000, tol=1e-5),
    )
    return model.fit(features, left)


def report_payment(customers):
    print("\nDoes payment method matter after accounting for other customer details?")
    accounts = customers.drop(columns=["customerID"])
    accounts = accounts.loc[:, ~accounts.columns.str.endswith("X")].copy()
    for column in accounts:
        if column[0].isupper():
            accounts[column] = pd.to_numeric(accounts[column], errors="coerce")
    accounts = accounts.dropna()
    left = accounts["churn"].eq("Yes")
    features = accounts.drop(columns="churn")
    controls = features.drop(columns=PAYMENT)
    full = fit_churn(features, left)
    baseline = fit_churn(controls, left)

    # Compare nested models on the same records, then average predictions over
    # the same account mix for every payment method.
    methods = sorted(features[PAYMENT].unique())
    full_loss = log_loss(left, full.predict_proba(features), normalize=False)
    base_loss = log_loss(left, baseline.predict_proba(controls), normalize=False)
    p_value = chi2.sf(2 * (base_loss - full_loss), len(methods) - 1)
    rates = {
        method: full.predict_proba(features.assign(**{PAYMENT: method}))[:, 1].mean()
        for method in methods
    }
    answer = ("Yes, payment method was linked to churn" if p_value < 0.05 else
              "The data did not show a clear link between payment method and churn")
    print(f"  {answer} after adjustment ({len(accounts):,} complete accounts, "
          f"overall statistical test p = {p_value:.2g}).")
    print("  Estimated churn for each payment method using the same mix of customer, "
          "service, contract, tenure and billing details:")
    for method, rate in sorted(rates.items(), key=lambda item: -item[1]):
        print(f"    {method.replace('_', ' ')}: {rate:.1%}")
    print("  These records show an association. Whether switching payment methods would "
          "reduce churn would need a separate test.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    report_fiber(customers)
    report_payment(customers)


if __name__ == "__main__":
    main()
