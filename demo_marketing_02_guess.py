"""Estimate campaign response and shopping counts for the retailer."""

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from demo_marketing_01_remember import CHANNELS, load_customers


def campaign(customers, signup_fields):
    fields = signup_fields + CHANNELS + [
        "RECENCY", "CUSTOMER_DAYS", "MNTTOTAL", "MNTWINES",
        "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4", "ACCEPTEDCMP5",
    ]
    known = customers.dropna(subset=["RESPONSE"])
    train, test = train_test_split(known, test_size=0.25, random_state=42,
                                   stratify=known["RESPONSE"])
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(train[fields], train["RESPONSE"])
    scores = pd.Series(model.predict_proba(test[fields])[:, 1], index=test.index)
    priority = scores.nlargest(max(1, len(test) // 10))
    row, chance = priority.index[0], priority.iloc[0]
    answer = "Yes" if chance >= 0.5 else "No"
    print("Will this customer say yes to the next campaign?")
    print(f"  Example priority customer (CSV row {row}) — {answer}, "
          f"with an estimated {chance:.0%} chance of saying yes.")
    print(f"  In the historical test, {test.loc[priority.index, 'RESPONSE'].mean():.0%} "
          f"of the top-scoring tenth said yes, versus {test['RESPONSE'].mean():.0%} "
          "of all test customers.")
    print("  For a limited call budget, start with the highest estimated chances.")
    print("  The estimate assumes the customer history is available before the call.")


def shopping(customers, signup_fields):
    train, test = train_test_split(customers, test_size=0.25, random_state=42)
    example = test.iloc[[0]]
    print("\nHow often will a new sign-up shop with us?")
    print(f"  Example sign-up uses profile details from CSV row {example.index[0]}.")
    print("  Estimates cover the same period as the recorded purchase counts.")
    print("  The CSV does not specify that period, so these are counts without a time rate.")
    online, catalog, store = CHANNELS
    for target, label in [(store, "In store"), (online, "Online"), (catalog, "By catalog")]:
        known_train = train.dropna(subset=[target])
        known_test = test.dropna(subset=[target])
        model = HistGradientBoostingRegressor(loss="poisson", random_state=42)
        baseline = DummyRegressor(strategy="mean")
        x_train, y_train = known_train[signup_fields], known_train[target]
        x_test, y_test = known_test[signup_fields], known_test[target]
        model.fit(x_train, y_train)
        baseline.fit(x_train, y_train)
        estimate = model.predict(example[signup_fields])[0]
        error = mean_absolute_error(y_test, model.predict(x_test))
        baseline_error = mean_absolute_error(y_test, baseline.predict(x_test))
        print(f"  {label} — about {estimate:.1f} purchases "
              f"(average test error {error:.1f}, versus {baseline_error:.1f} "
              "using the same estimate for everyone).")


def main():
    customers = load_customers()
    signup_fields = ["AGE", "INCOME", "KIDHOME", "TEENHOME"] + [
        field for field in customers if field.startswith(("MARITAL_", "EDUCATION_"))
    ]
    campaign(customers, signup_fields)
    shopping(customers, signup_fields)


if __name__ == "__main__":
    main()
