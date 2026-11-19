"""Predict campaign acceptance and shopping counts for the marketing team."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2  # Source CSV line numbers include the header.
    profile = ["AGE", "INCOME", "KIDHOME", "TEENHOME"] + [
        name for name in customers if name.startswith(("MARITAL_", "EDUCATION_"))
    ]
    channels = dict(zip(CHANNELS, ("Online", "By catalog", "In store")))

    print("Will this customer say yes to the next campaign?")
    outreach = customers.dropna(subset=[RESPONSE])
    # Explicitly use information that could be known before the recorded offer.
    before_offer = profile + [
        name for name in customers if name.startswith("ACCEPTEDCMP") and name[-1].isdigit()
    ]
    train, test = train_test_split(
        outreach, test_size=0.25, random_state=42, stratify=outreach[RESPONSE]
    )
    classifier = make_pipeline(
        SimpleImputer(strategy="median"), RandomForestClassifier(random_state=42)
    )
    classifier.fit(train[before_offer], train[RESPONSE])
    chances = pd.Series(classifier.predict_proba(test[before_offer])[:, 1], index=test.index)
    first = chances.nlargest(max(1, len(test) // 10))
    line = first.index[0]
    chance = first.iloc[0]
    guess = "yes" if chance >= 0.5 else "no"
    print(f"  Example customer (CSV line {line}): {guess}, with an estimated "
          f"{chance:.0%} chance of saying yes to a similar offer.")
    print(f"  In the records set aside to check the model, "
          f"{test.loc[first.index, RESPONSE].mean():.0%} of the highest-scored 10% "
          f"said yes, compared with {test[RESPONSE].mean():.0%} overall.")

    print("\nHow often will a new sign-up shop in each channel?")
    train, test = train_test_split(
        customers.dropna(subset=CHANNELS), test_size=0.25, random_state=42
    )
    regressor = make_pipeline(
        SimpleImputer(strategy="median"), RandomForestRegressor(random_state=42)
    )
    regressor.fit(train[profile], train[CHANNELS])
    predictions = regressor.predict(test[profile])
    errors = mean_absolute_error(test[CHANNELS], predictions, multioutput="raw_values")

    # Use a real held-out profile as an example, with only sign-up fields supplied.
    example = test.iloc[0]
    print(f"  Example sign-up: age {example['AGE']:.0f}, income {example['INCOME']:,.0f}, "
          f"{example['KIDHOME']:.0f} children and {example['TEENHOME']:.0f} teens at home.")
    print("  Estimated purchases over the period covered by the records.")
    for channel, count, error in reversed(list(zip(CHANNELS, predictions[0], errors))):
        print(f"  {channels[channel]}: {count:.1f} purchases "
              f"(off by {error:.1f} purchases on average in the held-out records).")


if __name__ == "__main__":
    main()
