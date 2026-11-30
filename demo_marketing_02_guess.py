"""Predict campaign response and shopping frequency for example customers."""

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, load_customers


def show_campaign_guess(customers, signup_features):
    target = "RESPONSE+"
    features = signup_features + [
        name for name in customers if name.startswith("ACCEPTEDCMP") and name[-1].isdigit()
    ]
    known = customers.dropna(subset=[target])
    train, test = train_test_split(
        known, test_size=0.2, random_state=42, stratify=known[target]
    )
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=1000))
    model.fit(train[features], train[target])
    chances = model.predict_proba(test[features])[:, 1]
    answer = "Yes" if chances[0] >= 0.5 else "No"
    top_count = max(1, len(test) // 10)
    top_group = test.iloc[chances.argsort()[-top_count:]]

    print("1. Will this customer say yes to the next campaign?")
    print(f"   Example customer on CSV line {test.iloc[0]['csv_line']:.0f}. "
          f"Our guess is {answer.lower()}, with a {chances[0]:.0%} estimated chance of a yes.")
    print("   The guess uses sign-up details and answers to earlier campaigns.")
    print("   If call slots are limited, start with customers who have the highest chances.")
    print(f"   Among held-out customers, {top_group[target].mean():.0%} of the "
          f"highest-ranked 10% said yes, compared with {test[target].mean():.0%} overall.")


def show_shopping_guess(customers, signup_features):
    known = customers.dropna(subset=CHANNELS)
    train, test = train_test_split(known, test_size=0.2, random_state=42)
    model = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestRegressor(min_samples_leaf=10, random_state=42))
    model.fit(train[signup_features], train[CHANNELS])
    predictions = model.predict(test[signup_features])
    errors = dict(zip(CHANNELS, mean_absolute_error(
        test[CHANNELS], predictions, multioutput="raw_values"
    )))
    example = dict(zip(CHANNELS, predictions[0]))

    print("\n2. How often will a new sign-up shop with us?")
    print(f"   This example uses only sign-up details from the held-out customer on "
          f"CSV line {test.iloc[0]['csv_line']:.0f}.")
    print("   Expected purchases over the purchase-history period represented in the file:")
    for label, channel in [("In store", "NUMSTOREPURCHASES+"),
                           ("Online", "NUMWEBPURCHASES+"),
                           ("By catalog", "NUMCATALOGPURCHASES+")]:
        print(f"   {label}: {example[channel]:.1f} purchases. "
              f"Guesses were off by {errors[channel]:.1f} purchases on average "
              "for held-out customers.")
    print("   The file does not specify the length of that period.")


def main():
    customers = load_customers()
    signup_features = ["INCOME", "KIDHOME", "TEENHOME", "AGE"] + [
        name for name in customers if name.startswith(("MARITAL_", "EDUCATION_"))
    ]
    show_campaign_guess(customers, signup_features)
    show_shopping_guess(customers, signup_features)


if __name__ == "__main__":
    main()
