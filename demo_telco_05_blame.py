"""Profile fiber churn and compare payment methods after adjustment."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import readable


PAYMENT = "paymentMethod"


def describe_fiber(customers, left):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    churned = left.loc[fiber.index]
    print("1. What do fiber customers who leave have in common?")
    print(f"{churned.sum():,} of {len(fiber):,} fiber customers left ({churned.mean():.1%}).")
    print("                                  Left     Stayed")
    for column, value, label in [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("techSupport", "No", "No tech support"),
        ("onlineSecurity", "No", "No online security"),
        (PAYMENT, "Electronic_check", "Paid by electronic check"),
    ]:
        shares = fiber.dropna(subset=[column])[column].eq(value).groupby(churned).mean()
        print(f"  {label:<29} {shares[True]:>6.0%}     {shares[False]:>6.0%}")
    months = pd.to_numeric(fiber["tenure"], errors="coerce").groupby(churned).median()
    print(f"  {'Typical months as a customer':<29} {months[True]:>6.0f}     {months[False]:>6.0f}")


def payment_model(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    preprocess = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (make_pipeline(SimpleImputer(strategy="constant", fill_value="Unknown"),
                       OneHotEncoder(handle_unknown="ignore")), symbolic),
    )
    return make_pipeline(preprocess, LogisticRegression(max_iter=1000))


def compare_payment(customers, left):
    # An account ID identifies a row. Charge columns are observed predictors.
    features = customers.drop(columns=["customerID", "churn"])
    features = features.loc[:, ~features.columns.str.endswith("X")].copy()
    for name in features:
        if name[0].isupper():
            features[name] = pd.to_numeric(features[name], errors="coerce")
        else:
            features[name] = features[name].map(str, na_action="ignore")

    model = payment_model(features)
    model.fit(features, left)
    rates = {
        method: model.predict_proba(features.assign(paymentMethod=method))[:, 1].mean()
        for method in sorted(features[PAYMENT].dropna().unique())
    }

    print("\n2. Does payment method matter after accounting for other customer details?")
    print("Estimated churn if the same mix of customers were scored under each payment method,")
    print("keeping all other recorded customer details fixed:")
    for method, rate in sorted(rates.items(), key=lambda item: item[1], reverse=True):
        print(f"  {readable(method)}: {rate:.1%}")
    highest, lowest = max(rates, key=rates.get), min(rates, key=rates.get)
    gap = 100 * (rates[highest] - rates[lowest])
    print(f"{readable(highest)} had the highest estimated churn, {gap:.1f} percentage "
          f"points above {readable(lowest).lower()}.")

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    without = features.drop(columns=PAYMENT)
    auc_with = cross_val_score(model, features, left, cv=folds, scoring="roc_auc").mean()
    auc_without = cross_val_score(
        payment_model(without), without, left, cv=folds, scoring="roc_auc"
    ).mean()
    print(f"In held-out data, the model ranked a customer who left above one who stayed "
          f"{auc_with:.1%} of the time with payment method and {auc_without:.1%} without it.")
    print("The adjusted gap is an association. These records cannot tell us whether "
          "asking customers to switch payment methods would make them more likely to stay.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    left = customers["churn"].eq("Yes")
    describe_fiber(customers, left)
    compare_payment(customers, left)


if __name__ == "__main__":
    main()
