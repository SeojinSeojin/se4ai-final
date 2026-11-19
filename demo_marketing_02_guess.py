"""Estimate campaign response and shopping frequency from the marketing CSV."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


SIGNUP_FIELDS = ["AGE", "INCOME", "KIDHOME", "TEENHOME"]
CAMPAIGN_FIELDS = SIGNUP_FIELDS + [
    "RECENCY",
    "CUSTOMER_DAYS+",
    "ACCEPTEDCMP1",
    "ACCEPTEDCMP2",
    "ACCEPTEDCMP3",
    "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
]
RESPONSE = "RESPONSE+"
CHANNELS = {
    "NUMSTOREPURCHASES+": "In store",
    "NUMWEBPURCHASES+": "Online",
    "NUMCATALOGPURCHASES+": "By catalog",
}
SEED = 42


def main():
    csv_path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    # The selected fields are uppercase (numeric) under the MOOT convention.
    customers = pd.read_csv(csv_path, na_values="?")
    campaign = customers.dropna(subset=[RESPONSE])
    train, test = train_test_split(
        campaign, test_size=0.25, random_state=SEED, stratify=campaign[RESPONSE]
    )

    # Treat recency, tenure and campaigns 1–5 as known before the next call.
    classifier = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=SEED),
    )
    classifier.fit(train[CAMPAIGN_FIELDS], train[RESPONSE])
    scores = classifier.predict_proba(test[CAMPAIGN_FIELDS])[:, 1]
    # Use the first reserved row as an example, independently of its score.
    chance = scores[0]
    guess = "yes" if chance >= 0.5 else "no"

    print("Would this customer say yes to the next campaign?")
    print(f"  Example customer from the reserved data, CSV line {test.index[0] + 2}.")
    print(f"  Best guess: {guess}. Estimated chance of a yes: {chance:.0%}.")
    print("  With limited calls, start with the customers with the highest scores.")
    ranking = average_precision_score(test[RESPONSE], scores)
    print(
        f"  On reserved customers, average precision was {ranking:.0%} "
        f"versus a {test[RESPONSE].mean():.0%} yes rate."
    )
    print("  Higher average precision means more yes responses near the top of the call list.")

    # A new signup has a profile, but no retailer purchase or campaign history.
    targets = list(CHANNELS)
    shopping = customers.dropna(subset=targets)
    train, test = train_test_split(shopping, test_size=0.25, random_state=SEED)
    regressor = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED),
    )
    regressor.fit(train[SIGNUP_FIELDS], train[targets])
    predictions = regressor.predict(test[SIGNUP_FIELDS])
    errors = mean_absolute_error(test[targets], predictions, multioutput="raw_values")

    signup = pd.DataFrame([{"AGE": 40, "INCOME": 55000, "KIDHOME": 1, "TEENHOME": 0}])
    expected = regressor.predict(signup[SIGNUP_FIELDS])[0]
    print("\nHow often will a new signup shop with us?")
    print("  Example signup: age 40, income 55,000, one child and no teenagers at home.")
    for channel, count, error in zip(CHANNELS.values(), expected, errors):
        print(f"  {channel}: about {count:.1f} purchases (average error {error:.1f} purchases).")
    print("  These totals use the same purchase window as the historical records.")
    print("  The CSV does not specify how long that window is.")


if __name__ == "__main__":
    main()
