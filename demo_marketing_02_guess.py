"""Estimate campaign response and channel purchase counts from customer records."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
CHANNELS = {
    "NUMSTOREPURCHASES+": "In store",
    "NUMWEBPURCHASES+": "Online",
    "NUMCATALOGPURCHASES+": "By catalog",
}
SIGNUP_FEATURES = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
PRIOR_CAMPAIGNS = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))
SEED = 42


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for name in customers:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name])
    return customers


def build_model(features, estimator):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    return make_pipeline(preprocess, estimator)


def campaign_response(customers, profile):
    # Prior campaign decisions and profile information are available before a call.
    features = [*profile, *PRIOR_CAMPAIGNS]
    rows = customers.dropna(subset=[RESPONSE])
    train, test = train_test_split(
        rows, test_size=0.25, random_state=SEED, stratify=rows[RESPONSE]
    )
    model = build_model(features, LogisticRegression(max_iter=1000))
    model.fit(train[features], train[RESPONSE])
    scores = model.predict_proba(test[features])[:, 1]
    ranked = np.argsort(-scores, kind="stable")
    call_list = ranked[: int(np.ceil(len(test) * 0.20))]
    best = ranked[0]

    print("Who is likely to say yes to the next campaign?")
    print(f"  Example from the test group (CSV row {test.index[best] + 2}, counting the header):")
    print(f"  Estimated chance of a yes: {scores[best]:.0%}. Put this customer high on the call list.")
    print(f"  If the budget covers one in five customers, start with the highest scores.")
    print(f"  In the test group, {test[RESPONSE].iloc[call_list].mean():.0%} of that top fifth")
    print(f"  said yes, compared with {test[RESPONSE].mean():.0%} across all {len(test)} test customers.")
    print("  This estimates who will respond. The data cannot tell whether calling changes their answer.")


def shopping_frequency(customers, profile):
    targets = list(CHANNELS)
    rows = customers.dropna(subset=targets)
    train, test = train_test_split(rows, test_size=0.25, random_state=SEED)
    model = build_model(
        profile, RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=SEED)
    )
    model.fit(train[profile], train[targets])
    predictions = model.predict(test[profile])
    errors = mean_absolute_error(test[targets], predictions, multioutput="raw_values")
    baseline = (test[targets] - train[targets].median()).abs().mean()

    print("\nHow often might a new sign-up shop with us?")
    print("  Estimated purchase counts for an example sign-up profile taken from the test group")
    print(f"  (CSV row {test.index[0] + 2}, counting the header):")
    for channel, estimate, error, typical_error in zip(CHANNELS.values(), predictions[0], errors, baseline):
        print(f"  {channel}: about {estimate:.1f} purchases.")
        print(f"    Test estimates missed by {error:.1f} purchases on average")
        print(f"    versus {typical_error:.1f} using the same typical count for everyone.")
    print("  These are counts over the purchase history represented in the file.")
    print("  The file gives no purchase dates or fixed time window for a new sign-up.")
    print("  The estimates assume new sign-ups shop like existing customers with similar profiles.")


def main():
    customers = load_customers()
    # Use only information that could already be known at sign-up for the purchase forecasts.
    profile = [
        *SIGNUP_FEATURES,
        *(name for name in customers if name.startswith(("MARITAL_", "EDUCATION_"))),
    ]
    campaign_response(customers, profile)
    shopping_frequency(customers, profile)


if __name__ == "__main__":
    main()
