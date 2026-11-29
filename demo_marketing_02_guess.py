"""Estimate campaign response and purchase counts from retail customer records."""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SEED = 42
RESPONSE = "RESPONSE+"
CHANNELS = {
    "NUMSTOREPURCHASES+": "In store",
    "NUMWEBPURCHASES+": "Online",
    "NUMCATALOGPURCHASES+": "By catalog",
}


def campaign_forecast(customers, signup_features):
    features = signup_features + [
        "RECENCY", "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS",
        "MNTFISHPRODUCTS", "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
        "NUMDEALSPURCHASES+", *CHANNELS, "NUMWEBVISITSMONTH+",
        "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
        "ACCEPTEDCMP4", "ACCEPTEDCMP5", "COMPLAIN-",
    ]
    labeled = customers.dropna(subset=[RESPONSE])
    train, test = train_test_split(
        labeled, test_size=0.25, random_state=SEED, stratify=labeled[RESPONSE]
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    model.fit(train[features], train[RESPONSE])
    scores = pd.Series(model.predict_proba(test[features])[:, 1], index=test.index)
    priority = scores.nlargest(max(1, len(test) // 10))
    example_position = len(priority) // 2
    example = test.loc[priority.index[example_position]]
    chance = priority.iloc[example_position]
    guess = "yes" if chance >= 0.5 else "no"

    print("Will this customer say yes to the next campaign?")
    print(
        f"  Example existing customer (age {example['AGE']:.0f}, "
        f"last purchase {example['RECENCY']:.0f} days ago): "
        f"{guess}, with an estimated {chance:.0%} chance of saying yes."
    )
    print(
        f"  With a limited call budget, start with the highest scores. "
        f"In the {len(test)} records held back for testing, "
        f"{test.loc[priority.index, RESPONSE].mean():.0%} of the top "
        f"{len(priority)} customers said yes, compared with "
        f"{test[RESPONSE].mean():.0%} across the full test group."
    )
    print("  This assumes the shopping history was available before the call "
          "and the next campaign is similar.")


def signup_forecast(customers, features):
    train, test = train_test_split(customers, test_size=0.25, random_state=SEED)
    example = test[features].iloc[[0]]
    profile = example.iloc[0]

    print("\nHow often will a new sign-up buy through each channel?")
    print(
        f"  Example sign-up (age {profile['AGE']:.0f}, "
        f"household income {profile['INCOME']:,.0f}, "
        f"{profile['KIDHOME']:.0f} children and {profile['TEENHOME']:.0f} teens at home):"
    )
    for target, channel in CHANNELS.items():
        known_train = train.dropna(subset=[target])
        known_test = test.dropna(subset=[target])
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=150, min_samples_leaf=15, random_state=SEED
            ),
        )
        model.fit(known_train[features], known_train[target])
        baseline = DummyRegressor(strategy="median").fit(
            known_train[features], known_train[target]
        )
        test_features = known_test[features]
        actual = known_test[target]
        error = mean_absolute_error(actual, model.predict(test_features))
        baseline_error = mean_absolute_error(actual, baseline.predict(test_features))
        print(
            f"  {channel}: about {model.predict(example)[0]:.1f} purchases. "
            f"On held-out records, estimates missed by {error:.1f} purchases "
            f"on average (guessing the same median for everyone missed by "
            f"{baseline_error:.1f})."
        )
    print("  These counts use the purchase window represented in the CSV. "
          "The CSV gives no fixed forecast period or separate new-customer outcomes.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    signup_features = ["AGE", "INCOME", "KIDHOME", "TEENHOME"] + [
        column for column in customers
        if column.startswith(("MARITAL_", "EDUCATION_")) and not column.endswith("X")
    ]
    campaign_forecast(customers, signup_features)
    signup_forecast(customers, signup_features)


if __name__ == "__main__":
    main()
