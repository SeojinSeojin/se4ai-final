"""Profile fiber churn and compare payment methods after adjustment."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from demo_marketing_02_guess import RESPONSE
from demo_marketing_04_flow import fit_coupon_model
from demo_telco_03_remember import CHARGES, PROFILE


PAYMENT = "paymentMethod"


def describe_fiber(customers, left):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    departed = left.loc[fiber.index]
    print("1. What do fiber customers who leave tend to have in common?")
    print(f"{departed.sum():,} of {len(fiber):,} fiber customers left ({departed.mean():.1%}).")
    print("Among fiber customers with each detail recorded:")
    for field, value, label in [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("onlineSecurity", "No", f"No {PROFILE['onlineSecurity'].lower()}"),
        ("techSupport", "No", f"No {PROFILE['techSupport'].lower()}"),
        (PAYMENT, "Electronic_check", "Paid by electronic check"),
    ]:
        known = fiber[field].dropna()
        shares = known.eq(value).groupby(departed).mean()
        print(f"  {label} — {shares[True]:.1%} of those who left vs. "
              f"{shares[False]:.1%} of those who stayed")
    for field, label, money in [("tenure", "Tenure", False), (CHARGES, "Monthly bill", True)]:
        values = pd.to_numeric(fiber[field], errors="coerce").groupby(departed).median()
        leavers, stayers = (f"${v:.2f}" if money else f"{v:g} months" for v in (values[True], values[False]))
        print(f"  Median {label.lower()} — {leavers} for those who left vs. {stayers} for those who stayed")


def compare_payments(customers, left):
    customers = customers.dropna(subset=[PAYMENT])
    left = left.loc[customers.index]
    predictors = customers.drop(columns=["customerID", "churn"])
    predictors = predictors.loc[:, ~predictors.columns.str.endswith("X")]
    numeric = [name for name in predictors if name[0].isupper()]
    predictors[numeric] = predictors[numeric].apply(pd.to_numeric, errors="coerce")
    features = pd.get_dummies(predictors, columns=predictors.columns.difference(numeric),
                              dummy_na=True, dtype=float)
    payment_columns = features.columns[features.columns.str.startswith(f"{PAYMENT}_")]
    controls = features.columns.difference(payment_columns, sort=False).tolist()
    train, check = train_test_split(features, test_size=0.25, stratify=left, random_state=42)
    history = train.assign(**{RESPONSE: left})
    model = fit_coupon_model(history, list(features))
    baseline = fit_coupon_model(history, controls)
    loss = log_loss(left.loc[check.index], model.predict_proba(check))
    baseline_loss = log_loss(left.loc[check.index], baseline.predict_proba(check[controls]))

    print("\n2. Does payment method matter after accounting for other customer details?")
    print("For each payment method, we estimated churn for the same held-out customers, "
          "keeping their other recorded details fixed. Average estimated churn:")
    rates = {}
    for method in sorted(customers[PAYMENT].unique()):
        scenario = check.copy()
        scenario[payment_columns] = 0.0
        scenario[f"{PAYMENT}_{method}"] = 1.0
        rates[method] = model.predict_proba(scenario)[:, 1].mean()
        print(f"  {method.replace('_', ' ')} — {rates[method]:.1%}")
    highest = max(rates, key=rates.get)
    lowest = min(rates, key=rates.get)
    print(f"{highest.replace('_', ' ')} had the highest adjusted estimate, "
          f"{100 * (rates[highest] - rates[lowest]):.1f} percentage points above "
          f"{lowest.replace('_', ' ').lower()}.")
    print(f"On held-out customers, prediction error (log loss, lower is better) was "
          f"{loss:.3f} with payment method and {baseline_loss:.3f} without it.")
    print("These records can show an association. A controlled trial would be needed "
          "to measure whether asking customers to switch payment methods reduces churn.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    left = customers["churn"].eq("Yes")
    describe_fiber(customers, left)
    compare_payments(customers, left)


if __name__ == "__main__":
    main()
