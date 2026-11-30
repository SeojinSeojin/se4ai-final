"""Estimate campaign acceptance and purchase counts from retailer records."""

from pathlib import Path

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


def read_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="raise")
    return customers


def preprocessing(features, scale=False):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    numeric_steps = [SimpleImputer(strategy="median", add_indicator=True)]
    if scale:
        numeric_steps.append(StandardScaler())
    return ColumnTransformer(
        [
            ("numeric", make_pipeline(*numeric_steps), numeric),
            (
                "symbolic",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                symbolic,
            ),
        ]
    )


def campaign_guess(customers):
    # Use signup information and prior campaign flags. The CSV has no
    # timestamps to establish when shopping aggregates became available.
    features = signup_features(customers) + [
        f"ACCEPTEDCMP{number}" for number in range(1, 6)
    ]
    known = customers.dropna(subset=[RESPONSE])
    history = known[features]
    response = known[RESPONSE]
    train, test, train_response, test_response = train_test_split(
        history, response, test_size=0.25, random_state=42, stratify=response
    )

    model = make_pipeline(
        preprocessing(features, scale=True),
        LogisticRegression(max_iter=2000),
    )
    model.fit(train, train_response)
    probabilities = pd.Series(model.predict_proba(test)[:, 1], index=test.index)
    # Demonstrate a limited budget by ranking the held-out customers.
    call_count = max(1, len(test) // 5)
    shortlist = probabilities.nlargest(call_count)
    shortlist_rate = test_response.loc[shortlist.index].mean()
    example_probability = probabilities.iloc[0]
    example_guess = "yes" if example_probability >= 0.5 else "no"

    print("Who is likely to say yes to the next campaign?")
    print(
        f"  Example customer from the test group (CSV row {test.index[0] + 2}): "
        f"{example_guess}, with an estimated {example_probability:.0%} chance of saying yes."
    )
    print(
        f"  If the budget covers about 1 in 5 customers, call the highest scores first. "
        f"In the test group, {shortlist_rate:.0%} of those {call_count} customers "
        f"said yes, compared with {test_response.mean():.0%} across all {len(test)}."
    )
    print("  The yes rates describe historical responses. Measuring the effect of a call would require a call test.")


def signup_features(customers):
    return ["AGE", "INCOME", "KIDHOME", "TEENHOME"] + [
        name for name in customers if name.startswith(("MARITAL_", "EDUCATION_"))
    ]


def shopping_guess(customers):
    features = signup_features(customers)
    targets = list(CHANNELS)
    known = customers.dropna(subset=targets)
    train, test, train_counts, test_counts = train_test_split(
        known[features], known[targets], test_size=0.25, random_state=42
    )
    model = make_pipeline(
        preprocessing(features),
        RandomForestRegressor(n_estimators=200, min_samples_leaf=15, random_state=42),
    )
    model.fit(train, train_counts)
    predictions = model.predict(test)
    errors = mean_absolute_error(test_counts, predictions, multioutput="raw_values")

    example = test.iloc[0]
    profile = ", ".join(
        f"{label} {example[name]:,.0f}" if pd.notna(example[name]) else f"{label} unknown"
        for name, label in [("AGE", "age"), ("INCOME", "income")]
    )
    print("\nHow often might a new sign-up shop with us?")
    print(f"  Example sign-up profile ({profile}, from CSV row {example.name + 2}).")
    for label, estimate, error in zip(CHANNELS.values(), predictions[0], errors):
        print(
            f"  {label}: about {estimate:.1f} purchases. "
            f"Test estimates were off by {error:.1f} purchases on average."
        )
    print(
        "  These are purchase counts over the history represented in the CSV. "
        "The file gives no common time window, so monthly or annual rates cannot be inferred."
    )


def main():
    customers = read_customers()
    campaign_guess(customers)
    shopping_guess(customers)


if __name__ == "__main__":
    main()
