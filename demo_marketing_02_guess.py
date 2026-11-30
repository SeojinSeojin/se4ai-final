"""Estimate campaign response and purchase counts from the marketing CSV."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
CHANNELS = {
    "NUMSTOREPURCHASES+": "In store",
    "NUMWEBPURCHASES+": "Online",
    "NUMCATALOGPURCHASES+": "By catalog",
}
SIGNUP_FIELDS = ["INCOME", "AGE", "KIDHOME", "TEENHOME"]


def report_campaign(customers, signup_fields):
    # These fields describe activity available before the campaign being scored.
    fields = signup_fields + [
        "RECENCY", "CUSTOMER_DAYS+", "MNTTOTAL", "NUMDEALSPURCHASES+",
        *CHANNELS, "NUMWEBVISITSMONTH+", "ACCEPTEDCMPOVERALL", "COMPLAIN-",
    ]
    labeled = customers.dropna(subset=[RESPONSE])
    train, test = train_test_split(
        labeled, test_size=0.25, random_state=42, stratify=labeled[RESPONSE]
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=200, min_samples_leaf=10, random_state=42),
    )
    model.fit(train[fields], train[RESPONSE])
    yes_column = list(model.classes_).index(1)
    scores = pd.Series(
        model.predict_proba(test[fields])[:, yes_column], index=test.index
    )
    example = scores.iloc[0]
    prediction = "yes" if example >= 0.5 else "no"
    priority = scores.nlargest(max(1, len(scores) // 5)).index

    print("Would this customer say yes to the next campaign?")
    print(f"  Example customer — estimated {example:.0%} chance of saying yes. "
          f"Best guess: {prediction}.")
    print("  If you can call only about 1 in 5 customers, start with the highest scores.")
    print(f"  In the historical check, {test.loc[priority, RESPONSE].mean():.0%} "
          f"of that group said yes, compared with {test[RESPONSE].mean():.0%} "
          "of all customers in the check.")


def report_purchases(customers, signup_fields):
    train, test = train_test_split(customers, test_size=0.25, random_state=42)
    example = test[signup_fields].iloc[[0]]
    print("\nHow often might a new sign-up buy from us?")
    print("  Example estimates use age, income, household and education details.")
    print("  The estimates cover the same purchase window as the historical counts.")
    for target, label in CHANNELS.items():
        known_train = train.dropna(subset=[target])
        known_test = test.dropna(subset=[target])
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=42),
        )
        model.fit(known_train[signup_fields], known_train[target])
        estimate = model.predict(example)[0]
        error = mean_absolute_error(
            known_test[target], model.predict(known_test[signup_fields])
        )
        print(f"  {label}: about {estimate:.1f} purchases "
              f"(historical estimates were off by {error:.1f} on average).")


def main():
    # All fields used here are uppercase numeric columns under the MOOT convention.
    customers = pd.read_csv(DATA, na_values="?")
    signup_fields = SIGNUP_FIELDS + [
        name for name in customers
        if name.startswith(("MARITAL_", "EDUCATION_")) and not name.endswith("X")
    ]
    report_campaign(customers, signup_fields)
    report_purchases(customers, signup_fields)


if __name__ == "__main__":
    main()
