"""Demonstrate campaign response and shopping predictions for Sam."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from demo_marketing_01_remember import CATALOG, DATA, RESPONSE, STORE, WEB


def signup_columns(customers):
    return ["AGE", "INCOME", "KIDHOME", "TEENHOME"] + [
        name for name in customers
        if name.startswith(("MARITAL_", "EDUCATION_")) and not name.endswith("X")
    ]


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2  # CSV line numbers include the header.

    # Assume the shopping history and earlier campaign results precede RESPONSE+.
    campaign = customers.dropna(subset=[RESPONSE])
    campaign_fields = [
        name for name in campaign if name != RESPONSE and not name.endswith("X")
    ]
    train, test = train_test_split(
        campaign, test_size=0.25, random_state=42, stratify=campaign[RESPONSE]
    )
    response_model = make_pipeline(
        SimpleImputer(strategy="median"), RandomForestClassifier(random_state=42)
    )
    response_model.fit(train[campaign_fields], train[RESPONSE])
    chances = response_model.predict_proba(test[campaign_fields])[:, 1]
    example = test.index[0]
    chance = chances[0]
    answer = "Yes" if chance >= 0.5 else "No"
    ranking_score = roc_auc_score(test[RESPONSE], chances)

    print("Will this customer say yes to the next campaign?")
    print(f"Example customer on CSV line {example}: {answer}, with an estimated "
          f"{chance:.0%} chance of saying yes.")
    print(f"On customers held back for testing, the model ranked a buyer who said "
          f"yes above one who said no {ranking_score:.0%} of the time (ties count half).")
    print("With a limited call budget, start with the highest estimated chances.")

    signup_fields = signup_columns(customers)
    channels = [STORE, WEB, CATALOG]
    shoppers = customers.dropna(subset=channels)
    train, test = train_test_split(shoppers, test_size=0.25, random_state=42)
    shopping_model = make_pipeline(
        SimpleImputer(strategy="median"), RandomForestRegressor(random_state=42)
    )
    shopping_model.fit(train[signup_fields], train[channels])
    estimates = shopping_model.predict(test[signup_fields])
    errors = mean_absolute_error(test[channels], estimates, multioutput="raw_values")

    print("\nHow often will a new sign-up shop with us?")
    print(f"Using only sign-up details from example CSV line {test.index[0]}, "
          "here are the expected purchase counts.")
    print("The counts cover the period represented in the data.")
    for channel, count, error in zip(("In store", "Online", "By catalog"), estimates[0], errors):
        print(f"  {channel}: {count:.1f} purchases (average test error {error:.1f} purchases).")


if __name__ == "__main__":
    main()
