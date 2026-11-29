"""Estimate campaign response and purchase counts from historical customer records."""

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
RESPONSE = "RESPONSE+"
CHANNELS = {
    "NUMSTOREPURCHASES+": "In store",
    "NUMWEBPURCHASES+": "Online",
    "NUMCATALOGPURCHASES+": "By catalog",
}
SIGNUP_FIELDS = ["INCOME", "KIDHOME", "TEENHOME", "AGE"]
CALL_HISTORY = [
    "RECENCY", "CUSTOMER_DAYS+", "MNTTOTAL", "NUMDEALSPURCHASES+",
    *CHANNELS, "NUMWEBVISITSMONTH+", "COMPLAIN-",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4", "ACCEPTEDCMP5",
]


def campaign_demo(customers, signup_fields):
    records = customers.dropna(subset=[RESPONSE])
    features = records[signup_fields + CALL_HISTORY]
    response = records[RESPONSE].astype(int)
    train_x, test_x, train_y, test_y = train_test_split(
        features, response, test_size=0.25, random_state=42, stratify=response
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    model.fit(train_x, train_y)
    yes_chances = model.predict_proba(test_x)[:, 1]
    ranked = test_y.reset_index(drop=True).to_frame("said_yes").assign(chance=yes_chances)
    # Use a fixed share to show how ranking could work with a limited call budget.
    priority = ranked.nlargest(max(1, len(ranked) // 5), "chance")
    example = priority.iloc[0]["chance"]
    guess = "Yes" if example >= 0.5 else "No"

    print("Will this customer say yes to the next campaign?")
    print(f"  Example customer at the top of the call list: {guess} "
          f"(estimated chance of saying yes: {example:.0%}).")
    print(f"  In {len(test_y):,} customers held out for testing, "
          f"{priority['said_yes'].mean():.1%} of the top fifth by score said yes, "
          f"compared with {test_y.mean():.1%} across the whole test group.")
    print("  If you have a fixed call budget, start with the highest scores. "
          "These scores estimate who will say yes. The data does not show "
          "how much a phone call changes that chance.")


def signup_demo(customers, signup_fields):
    records = customers.dropna(subset=list(CHANNELS))
    train_x, test_x, train_y, test_y = train_test_split(
        records[signup_fields], records[list(CHANNELS)],
        test_size=0.25, random_state=42,
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=200, min_samples_leaf=15, random_state=42),
    )
    model.fit(train_x, train_y)
    predictions = model.predict(test_x)
    typical = DummyRegressor(strategy="median").fit(train_x, train_y)
    model_errors = mean_absolute_error(test_y, predictions, multioutput="raw_values")
    typical_errors = mean_absolute_error(
        test_y, typical.predict(test_x), multioutput="raw_values"
    )

    print("\nHow often will a new sign-up shop with us?")
    print("  Example sign-up: age 40, income 55,000, one child and no teens at home, "
          "married, with a graduation-level education.")
    profile = pd.DataFrame(0, index=[0], columns=signup_fields)
    profile.loc[0, ["AGE", "INCOME", "KIDHOME", "MARITAL_MARRIED",
                    "EDUCATION_GRADUATION"]] = [40, 55000, 1, 1, 1]
    for label, count, error, baseline in zip(
        CHANNELS.values(), model.predict(profile)[0], model_errors, typical_errors
    ):
        print(f"  {label}: about {count:.1f} purchases. On held-out customers, "
              f"estimates were off by {error:.1f} purchases on average "
              f"({baseline:.1f} using the same typical count for everyone).")
    print("  These estimates use only information we could ask for at sign-up. "
          "They use the dataset's historical counting period, whose length is unspecified.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    # All selected fields are numeric under the MOOT naming convention.
    customers = customers.loc[:, [
        name for name in customers if name[0].isupper() and not name.endswith("X")
    ]].apply(pd.to_numeric)
    signup_fields = SIGNUP_FIELDS + [
        name for name in customers if name.startswith(("MARITAL_", "EDUCATION_"))
    ]
    campaign_demo(customers, signup_fields)
    signup_demo(customers, signup_fields)


if __name__ == "__main__":
    main()
