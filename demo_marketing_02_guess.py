"""Estimate campaign response and shopping frequency for Sam."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA


RESPONSE = "RESPONSE+"
SIGNUP = ["AGE", "INCOME", "KIDHOME", "TEENHOME"]


def show_campaign_guess(customers):
    known = customers.dropna(subset=[RESPONSE])
    features = SIGNUP + [
        "RECENCY", "MNTWINES", "CUSTOMER_DAYS+", *CHANNELS,
        "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
        "ACCEPTEDCMP4", "ACCEPTEDCMP5",
    ]
    train, test = train_test_split(
        known, test_size=0.25, random_state=42, stratify=known[RESPONSE]
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    model.fit(train[features], train[RESPONSE])
    scores = model.predict_proba(test[features])[:, 1]
    chance = scores[0]
    label = "Yes" if chance >= 0.5 else "No"

    print("1. Will this customer say yes to the next campaign?")
    print(f"Example customer on CSV line {test.index[0]}: {label}, "
          f"with an estimated {chance:.0%} chance of saying yes.")
    print("The yes/no guess uses a 50% cutoff. For a fixed call budget, "
          "start with the highest estimated chances.")
    top_count = max(1, len(test) // 10)
    top_rate = test[RESPONSE].iloc[scores.argsort()[-top_count:]].mean()
    print(f"In the test group, {top_rate:.0%} of the top-ranked 10% "
          f"actually said yes, compared with {test[RESPONSE].mean():.0%} overall.")


def show_shopping_guess(customers):
    train, test = train_test_split(
        customers.dropna(subset=CHANNELS), test_size=0.25, random_state=42
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(min_samples_leaf=10, random_state=42),
    )
    model.fit(train[SIGNUP], train[CHANNELS])
    guesses = model.predict(test[SIGNUP])
    errors = mean_absolute_error(test[CHANNELS], guesses, multioutput="raw_values")
    estimates = dict(zip(CHANNELS, zip(guesses[0], errors)))

    print("\n2. How often might a new sign-up shop with us?")
    print(f"Example sign-up using the profile on CSV line {test.index[0]}. "
          "The estimate uses only age, income and children or teens at home.")
    print("These are estimated purchase counts for the period covered by "
          "the dataset. Its length is unspecified.")
    for channel, label in [
        ("NUMSTOREPURCHASES+", "In store"),
        ("NUMWEBPURCHASES+", "Online"),
        ("NUMCATALOGPURCHASES+", "By catalog"),
    ]:
        estimate, error = estimates[channel]
        print(f"  {label}: {estimate:.1f} purchases "
              f"(average error on held-back customers: {error:.1f} purchases)")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    show_campaign_guess(customers)
    show_shopping_guess(customers)


if __name__ == "__main__":
    main()
