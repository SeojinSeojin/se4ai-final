"""Predict campaign response and shopping counts from the marketing CSV."""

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
SIGNUP_EXAMPLE = {"AGE": 45, "INCOME": 50000, "KIDHOME": 1, "TEENHOME": 0}
SEED = 42


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for column in customers:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column])
    return customers


def campaign_response(customers):
    # Use information assumed to be available before the next campaign.
    features = [
        *SIGNUP_EXAMPLE,
        "RECENCY",
        "CUSTOMER_DAYS+",
        *CHANNELS,
        "NUMDEALSPURCHASES+",
        "NUMWEBVISITSMONTH+",
        "ACCEPTEDCMP1",
        "ACCEPTEDCMP2",
        "ACCEPTEDCMP3",
        "ACCEPTEDCMP4",
        "ACCEPTEDCMP5",
    ]
    known = customers.dropna(subset=[RESPONSE])
    train, test = train_test_split(
        known, test_size=0.25, random_state=SEED, stratify=known[RESPONSE]
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=250, min_samples_leaf=8, random_state=SEED),
    )
    model.fit(train[features], train[RESPONSE])
    yes_column = list(model.classes_).index(1)
    scores = pd.Series(model.predict_proba(test[features])[:, yes_column], index=test.index)
    priority = scores.nlargest(max(1, len(scores) // 5))
    example = priority.index[0]
    chance = priority.iloc[0]
    guess = "yes" if chance >= 0.5 else "no"

    print("1. Will this customer say yes to the next campaign?")
    print(f"   Example customer (CSV line {example + 2})")
    print(f"   Best guess: {guess}. Estimated chance of saying yes: {chance:.0%}.")
    print("   With a limited call budget, start with customers who score highest.")
    print(
        f"   In a check on {len(test):,} customers held out from training, "
        f"{test.loc[priority.index, RESPONSE].mean():.0%} of the highest-scoring fifth "
        f"said yes, compared with {test[RESPONSE].mean():.0%} overall."
    )


def shopping_counts(customers):
    features = list(SIGNUP_EXAMPLE)
    targets = list(CHANNELS)
    known = customers.dropna(subset=targets)
    train, test = train_test_split(known, test_size=0.25, random_state=SEED)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=250, min_samples_leaf=10, random_state=SEED),
    )
    model.fit(train[features], train[targets])
    example = pd.DataFrame([SIGNUP_EXAMPLE], columns=features)
    predictions = model.predict(example)[0]
    errors = mean_absolute_error(
        test[targets], model.predict(test[features]), multioutput="raw_values"
    )

    print("\n2. How often might a new customer shop with us?")
    print("   Example sign-up: age 45, income 50,000, one child and no teens at home.")
    print("   Estimated purchases over the period covered by the historical purchase counts:")
    for channel, prediction, error in zip(CHANNELS.values(), predictions, errors):
        print(f"   {channel}: {prediction:.1f} purchases (average error: {error:.1f}).")
    print("   The CSV gives no time window for these counts, so we can't give a monthly rate.")
    print("   The model uses only profile details that could be collected at sign-up.")


if __name__ == "__main__":
    customers = load_customers()
    campaign_response(customers)
    shopping_counts(customers)
