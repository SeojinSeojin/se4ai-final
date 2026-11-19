"""Describe fiber churn and compare payment methods at the same customer mix."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_telco_01_remember import DATA, readable, show_pattern


PAYMENT = "paymentMethod"


def fit_churn(train, columns):
    numeric = [column for column in columns if column[0].isupper()]
    symbolic = [column for column in columns if column not in numeric]
    model = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            (OneHotEncoder(handle_unknown="ignore"), symbolic),
        ),
        LogisticRegression(max_iter=1000),
    )
    return model.fit(train[columns], train["left"])


def main():
    customers = pd.read_csv(DATA, na_values=["?", " "])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    features = [
        column for column in customers
        if column not in {"customerID", "churn"} and not column.endswith("X")
    ]
    customers["left"] = customers["churn"].eq("Yes")

    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")].copy()
    left = fiber.loc[fiber["left"]]
    stayed = fiber.loc[~fiber["left"]]
    print("1. What do fiber customers who left tend to have in common?")
    print(f"{len(left):,} of {len(fiber):,} fiber customers left ({fiber['left'].mean():.0%}).")
    for column, value, description in [
        ("contract", "Month_to_month", "Had a month-to-month contract"),
        ("techSupport", "No", "Had no tech support"),
        ("onlineSecurity", "No", "Had no online security"),
    ]:
        left_share = left[column].dropna().eq(value).mean()
        stayed_share = stayed[column].dropna().eq(value).mean()
        print(f"  {description} — {left_share:.0%} of those who left, "
              f"versus {stayed_share:.0%} of those who stayed (known answers).")
    # Interpret the tenure labels as months for the customer profile.
    fiber["tenure"] = pd.to_numeric(fiber["tenure"], errors="coerce")
    show_pattern(fiber, "left", {"tenure": "customer tenure in months"}, "left")

    print("\n2. Does payment method matter after accounting for other customer details?")
    known_payment = customers.dropna(subset=[PAYMENT])
    train, test = train_test_split(
        known_payment, test_size=0.30, random_state=42, stratify=known_payment["left"]
    )
    controls = [column for column in features if column != PAYMENT]
    full = fit_churn(train, features)
    reduced = fit_churn(train, controls)
    full_loss = log_loss(test["left"], full.predict_proba(test[features]))
    reduced_loss = log_loss(test["left"], reduced.predict_proba(test[controls]))

    print("Estimated churn if the same mix of customers were scored under each "
          "payment method, keeping their other recorded details fixed:")
    rates = {
        method: full.predict_proba(test[features].assign(**{PAYMENT: method}))[:, 1].mean()
        for method in sorted(train[PAYMENT].unique())
    }
    for method, rate in sorted(rates.items(), key=lambda item: -item[1]):
        print(f"  {readable(method).capitalize()} — {rate:.1%}")
    difference = max(rates.values()) - min(rates.values())
    print(f"The highest and lowest adjusted estimates differ by {100 * difference:.1f} "
          "percentage points.")
    improvement = (reduced_loss - full_loss) / reduced_loss
    if improvement > 0:
        print(f"Payment method helped predict churn on held-back records "
              f"({improvement:.1%} lower prediction error on the log-loss measure).")
    else:
        print("Including payment method did not improve predictions on held-back records.")
    print("These records can show an association. Whether asking customers to switch "
          "payment methods would reduce churn remains unknown.")


if __name__ == "__main__":
    main()
