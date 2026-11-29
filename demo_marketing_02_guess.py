"""Estimate campaign response and shopping frequency for Sam."""

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from demo_marketing_01_remember import load_customers


RESPONSE = "RESPONSE+"
CHANNELS = {
    "In store": "NUMSTOREPURCHASES+",
    "Online": "NUMWEBPURCHASES+",
    "By catalog": "NUMCATALOGPURCHASES+",
}


def main():
    customers = load_customers()
    # Limit the new sign-up model to information available at registration.
    signup = [
        col for col in customers
        if col in {"AGE", "INCOME", "KIDHOME", "TEENHOME"}
        or col.startswith(("MARITAL_", "EDUCATION_"))
    ]
    # Assume recorded shopping activity and campaigns 1–5 precede RESPONSE.
    history = signup + list(CHANNELS.values()) + [
        "RECENCY", "MNTTOTAL", "NUMDEALSPURCHASES+", "NUMWEBVISITSMONTH+",
        "COMPLAIN-", "CUSTOMER_DAYS+",
        *[f"ACCEPTEDCMP{i}" for i in range(1, 6)],
    ]
    campaign = customers.dropna(subset=[RESPONSE])
    train, test = train_test_split(
        campaign, test_size=0.25, random_state=42, stratify=campaign[RESPONSE]
    )
    classifier = make_pipeline(
        SimpleImputer(strategy="median"), RandomForestClassifier(random_state=42)
    )
    classifier.fit(train[history], train[RESPONSE])
    chance = classifier.predict_proba(test[history])[:, 1]
    answer = "Yes" if chance[0] > 0.5 else "No"

    print("1. Will this customer say yes to the next campaign?")
    print(f"Example customer (CSV line {test.index[0]}) — {answer}, "
          f"with an estimated {chance[0]:.0%} chance of saying yes.")
    print("The estimate uses shopping history and assumes campaigns 1–5 came "
          "before the recorded response.")
    top = chance.argsort()[-max(1, len(test) // 10):]
    print(f"In the test group, {test[RESPONSE].iloc[top].mean():.0%} of the "
          f"highest-ranked 10% said yes, compared with {test[RESPONSE].mean():.0%} overall.")
    print("For a limited call budget, start with the highest estimated chances.")

    counts = list(CHANNELS.values())
    train, test = train_test_split(
        customers.dropna(subset=counts), test_size=0.25, random_state=42
    )
    regressor = make_pipeline(
        SimpleImputer(strategy="median"), RandomForestRegressor(random_state=42)
    )
    regressor.fit(train[signup], train[counts])
    estimates = regressor.predict(test[signup])
    errors = mean_absolute_error(test[counts], estimates, multioutput="raw_values")

    print("\n2. How often might a new sign-up shop with us?")
    print(f"Example sign-up uses only registration details from CSV line {test.index[0]}.")
    print("Estimates are purchase counts over the period represented in the data.")
    for channel, estimate, error in zip(CHANNELS, estimates[0], errors):
        print(f"{channel} — about {estimate:.1f} purchases "
              f"(average error on held-out customers was {error:.1f} purchases).")


if __name__ == "__main__":
    main()
