"""Predict campaign response and shopping frequency from customer records."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
PURCHASES = {
    "In store": "NUMSTOREPURCHASES+",
    "Online": "NUMWEBPURCHASES+",
    "By catalog": "NUMCATALOGPURCHASES+",
}
SIGNUP_FIELDS = ("INCOME", "AGE", "KIDHOME", "TEENHOME")


def read_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="raise")
    return customers


def with_preprocessing(estimator):
    return make_pipeline(
        ColumnTransformer(
            [
                ("numeric", SimpleImputer(strategy="median"),
                 make_column_selector(dtype_include="number")),
                ("symbolic", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                           OneHotEncoder(handle_unknown="ignore")),
                 make_column_selector(dtype_exclude="number")),
            ]
        ),
        estimator,
    )


def guess_campaign(customers):
    labeled = customers.dropna(subset=[RESPONSE])
    # The predictors must already be known when the call list is drawn up.
    fields = [
        name for name in labeled.columns
        if name in SIGNUP_FIELDS or name in ("RECENCY", "CUSTOMER_DAYS+", "COMPLAIN-")
        or name.startswith(("MNT", "NUM", "MARITAL_", "EDUCATION_"))
        or name in ("ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
                    "ACCEPTEDCMP4", "ACCEPTEDCMP5")
    ]
    x_train, x_test, y_train, y_test = train_test_split(
        labeled[fields], labeled[RESPONSE], test_size=0.25,
        random_state=42, stratify=labeled[RESPONSE],
    )
    model = with_preprocessing(
        RandomForestClassifier(n_estimators=200, min_samples_leaf=8, random_state=42)
    )
    model.fit(x_train, y_train)
    chances = model.predict_proba(x_test)[:, list(model.classes_).index(1)]
    answer = "yes" if chances[0] >= 0.5 else "no"

    print("Will this customer say yes to the next campaign?")
    print(f"  Example customer: {answer}, with an estimated {chances[0]:.0%} chance of saying yes.")
    print("  When calls are limited, start with customers with the highest estimated chances.")
    top_fifth = chances.argsort()[::-1][:max(1, len(chances) // 5)]
    top_yes_rate = y_test.iloc[top_fifth].mean()
    print(f"  In the test group, {top_yes_rate:.0%} of the highest-ranked fifth said yes,")
    print(f"  compared with {y_test.mean():.0%} of the whole group.")
    print("  This assumes past campaigns and shopping history were known before the call.")


def guess_shopping(customers):
    # Use only fields assumed to be collected at signup, with no shopping history.
    fields = [name for name in customers.columns
              if name in SIGNUP_FIELDS or name.startswith(("MARITAL_", "EDUCATION_"))]
    train, test = train_test_split(customers, test_size=0.25, random_state=42)
    example = test.iloc[[0]][fields]
    profile = example.iloc[0]
    print("\nHow often will a new sign-up shop with us?")
    print(f"  Example sign-up: age {profile['AGE']:g}, reported income {profile['INCOME']:,.0f},")
    print(f"  with {profile['KIDHOME']:g} children and {profile['TEENHOME']:g} teens at home.")
    print("  Estimates are purchase counts over the period covered by the data.")
    print("  The file does not specify a monthly or yearly period.")
    for channel, target in PURCHASES.items():
        labeled_train = train.dropna(subset=[target])
        labeled_test = test.dropna(subset=[target])
        model = with_preprocessing(
            RandomForestRegressor(n_estimators=200, min_samples_leaf=8, random_state=42)
        )
        model.fit(labeled_train[fields], labeled_train[target])
        count = model.predict(example)[0]
        error = mean_absolute_error(labeled_test[target], model.predict(labeled_test[fields]))
        print(f"  {channel}: about {count:.1f} purchases (average error {error:.1f} purchases"
              " on customers held out of training).")


def main():
    customers = read_customers()
    guess_campaign(customers)
    guess_shopping(customers)


if __name__ == "__main__":
    main()
