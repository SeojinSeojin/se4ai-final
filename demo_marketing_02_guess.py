"""Predict campaign acceptance and shopping counts for Sam."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from demo_marketing_01_remember import load_customers


SIGNUP_FIELDS = ["INCOME", "AGE", "KIDHOME", "TEENHOME"]
CHANNELS = {
    "NUMSTOREPURCHASES+": "In store",
    "NUMWEBPURCHASES+": "Online",
    "NUMCATALOGPURCHASES+": "By catalog",
}


def campaign_guess(data):
    response = "RESPONSE+"
    fields = SIGNUP_FIELDS + ["RECENCY", "CUSTOMER_DAYS+", *CHANNELS]
    fields += [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
    known = data.dropna(subset=[response])
    train, test = train_test_split(
        known, test_size=0.25, random_state=42, stratify=known[response]
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(min_samples_leaf=10, random_state=42),
    )
    model.fit(train[fields], train[response])
    scores = pd.Series(model.predict_proba(test[fields])[:, 1], index=test.index)

    # Illustrate a limited budget by scoring the highest-ranked fifth.
    shortlist = scores.nlargest(max(1, len(scores) // 5))
    example = shortlist.index[0]
    chance = shortlist.iloc[0]
    answer = "yes" if chance >= 0.5 else "no"
    print("Will this customer say yes to the next campaign?")
    print(f"Example customer on CSV line {example} (header is line 1). "
          f"We'd guess {answer}, with an estimated {chance:.0%} chance of a yes.")
    print(f"In the test group, {test.loc[shortlist.index, response].mean():.0%} "
          f"of the {len(shortlist)} highest-ranked customers accepted the recorded "
          f"offer, compared with {test[response].mean():.0%} of the full group.")
    print("The estimate assumes the next offer is similar and that shopping "
          "history is available before the call.")


def signup_guess(data):
    targets = list(CHANNELS)
    train, test = train_test_split(
        data.dropna(subset=targets), test_size=0.25, random_state=42
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(min_samples_leaf=10, random_state=42),
    )
    model.fit(train[SIGNUP_FIELDS], train[targets])
    errors = mean_absolute_error(
        test[targets], model.predict(test[SIGNUP_FIELDS]), multioutput="raw_values"
    )
    signup = pd.DataFrame([[50000, 40, 1, 0]], columns=SIGNUP_FIELDS)
    estimates = model.predict(signup)[0]

    print("\nHow often will a new sign-up shop with us?")
    print("Example sign-up aged 40, with income of 50,000, one child and no teens.")
    for channel, estimate, error in zip(CHANNELS.values(), estimates, errors):
        print(f"  {channel} — about {estimate:.1f} purchases "
              f"(test estimates were off by {error:.1f} on average).")
    print("These estimates use the purchase counts recorded for similar "
          "customers. The data gives no common period measured from sign-up.")


if __name__ == "__main__":
    customers = load_customers()
    campaign_guess(customers)
    signup_guess(customers)
