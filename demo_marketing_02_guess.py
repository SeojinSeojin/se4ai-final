"""Estimate campaign response and shopping frequency for Sam."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from demo_marketing_01_remember import CHANNELS


RESPONSE = "RESPONSE+"
PROFILE = ["AGE", "INCOME", "KIDHOME", "TEENHOME"]
SHOPPING = [f"NUM{channel.upper()}PURCHASES+" for channel in CHANNELS]
CAMPAIGN = PROFILE + SHOPPING + [
    "RECENCY", "CUSTOMER_DAYS+", "MNTTOTAL", "ACCEPTEDCMPOVERALL",
]


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")

    campaign = customers.dropna(subset=[RESPONSE])
    train, test = train_test_split(
        campaign, test_size=0.25, random_state=42, stratify=campaign[RESPONSE]
    )
    response_model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(min_samples_leaf=10, random_state=42),
    )
    response_model.fit(train[CAMPAIGN], train[RESPONSE])
    scores = response_model.predict_proba(test[CAMPAIGN])[:, 1]
    customer = test.iloc[[0]]
    chance = scores[0]
    guess = "yes" if chance >= 0.5 else "no"

    print("1. Will this customer say yes to the next campaign?")
    print(f"For the example customer on CSV line {customer.index[0] + 2}, "
          f"I'd guess {guess}. The model estimates a {chance:.0%} chance of a yes.")
    print("Use the score to rank customers for limited calling slots. "
          "The yes/no guess uses a 50% cutoff because no call costs or margins were supplied.")
    print(f"In the held-out check, {test[RESPONSE].mean():.0%} said yes overall. "
          f"Average precision was {average_precision_score(test[RESPONSE], scores):.0%} "
          "(higher is better for ranking, and random ranking has a baseline near the overall yes rate).")

    train, test = train_test_split(
        customers.dropna(subset=SHOPPING), test_size=0.25, random_state=42
    )
    shopping_model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(min_samples_leaf=10, random_state=42),
    )
    shopping_model.fit(train[PROFILE], train[SHOPPING])
    signup = pd.DataFrame([[45, 50_000, 1, 0]], columns=PROFILE)
    estimates = shopping_model.predict(signup)[0]
    errors = mean_absolute_error(
        test[SHOPPING], shopping_model.predict(test[PROFILE]), multioutput="raw_values"
    )

    print("\n2. How often will a new sign-up shop in each channel?")
    print("Example sign-up: age 45, income 50,000, one child and no teens at home.")
    for channel, label in [("Store", "In store"), ("Web", "Online"), ("Catalog", "By catalog")]:
        i = CHANNELS.index(channel)
        print(f"  {label}: about {estimates[i]:.1f} purchases "
              f"(off by {errors[i]:.1f} purchases on average in the held-out check).")
    print("The estimates use only sign-up details and refer to the purchase-count "
          "period in the file. The file gives no time unit for those counts.")


if __name__ == "__main__":
    main()
