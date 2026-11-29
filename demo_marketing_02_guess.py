"""Demonstrate campaign response and purchase count predictions for Sam."""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


DATA_PATH = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
PAST_CAMPAIGNS = [f"ACCEPTEDCMP{number}" for number in range(1, 6)]
CHANNELS = {
    "NUMSTOREPURCHASES+": "In store",
    "NUMWEBPURCHASES+": "Online",
    "NUMCATALOGPURCHASES+": "By catalog",
}
SEED = 42


def campaign_demo(customers, signup_fields):
    records = customers.dropna(subset=[RESPONSE])
    # Use fields that can be known before the call. The timing of the
    # spending and visit totals relative to the response is unspecified.
    fields = signup_fields + PAST_CAMPAIGNS
    train, test = train_test_split(
        records, test_size=0.25, random_state=SEED, stratify=records[RESPONSE]
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=200, min_samples_leaf=12, random_state=SEED),
    )
    model.fit(train[fields], train[RESPONSE])
    scores = pd.Series(model.predict_proba(test[fields])[:, 1], index=test.index)

    # A fifth of the list illustrates a limited budget. Any budget can
    # use the same ranking and set its own cutoff.
    priority = scores.nlargest(max(1, len(test) // 5))
    example = scores.index[0]
    decision = "Yes, put them on the call list" if example in priority.index else (
        "No, save the call for a higher-ranked customer"
    )

    print("Should we call this customer about the next campaign?")
    print(f"  Example customer (CSV record {example + 1}): {scores.loc[example]:.0%} estimated chance of saying yes.")
    print(f"  If we can call only one in five customers: {decision}.")
    print(f"  In a check on {len(test):,} held-out customers, "
          f"{test.loc[priority.index, RESPONSE].mean():.0%} of the top-ranked fifth said yes, "
          f"compared with {test[RESPONSE].mean():.0%} across the full group.")
    print("  Start with the highest scores and work down until the call budget runs out.")
    print("  The scores estimate who will say yes. The data does not measure how many extra sales a call would generate.")


def shopping_demo(customers, signup_fields):
    targets = list(CHANNELS)
    records = customers.dropna(subset=targets)
    train, test = train_test_split(records, test_size=0.25, random_state=SEED)
    train_profiles, test_profiles = train[signup_fields], test[signup_fields]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=200, min_samples_leaf=12, random_state=SEED),
    )
    model.fit(train_profiles, train[targets])
    predictions = model.predict(test_profiles)
    baseline = DummyRegressor(strategy="median").fit(train_profiles, train[targets])
    errors = mean_absolute_error(test[targets], predictions, multioutput="raw_values")
    baseline_errors = mean_absolute_error(
        test[targets], baseline.predict(test_profiles), multioutput="raw_values"
    )

    print(f"\nHow often will a new sign-up shop with us? (Example profile from CSV record {test.index[0] + 1})")
    print("  The guess uses age, income, household, marital status and education.")
    print("  Counts are for the purchase period represented in the data. Its length is unspecified.")
    for channel, guess, error, baseline_error in zip(
        CHANNELS.values(), predictions[0], errors, baseline_errors
    ):
        print(f"  {channel}: about {guess:.1f} purchases. Average miss: {error:.1f} "
              f"purchases ({baseline_error:.1f} using the same typical count for everyone).")
    print(f"  Average misses were measured on {len(test):,} held-out customers.")


def main():
    # Keep identical records from appearing on both sides of a split.
    customers = pd.read_csv(DATA_PATH, na_values="?").drop_duplicates()
    signup_fields = ["AGE", "INCOME", "KIDHOME", "TEENHOME"] + [
        name for name in customers if name.startswith(("MARITAL_", "EDUCATION_"))
    ]
    campaign_demo(customers, signup_fields)
    shopping_demo(customers, signup_fields)


if __name__ == "__main__":
    main()
