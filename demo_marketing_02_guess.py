"""Estimate campaign response and channel purchases for Sam."""

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers


def guess_response(customers):
    target = "RESPONSE"
    labeled = customers[customers[target].isin([0, 1])]
    features = [
        "RECENCY", "CUSTOMER_DAYS", "MNTTOTAL", "NUMSTOREPURCHASES",
        "NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "ACCEPTEDCMPOVERALL",
    ]
    train, test = train_test_split(
        labeled, test_size=0.2, random_state=42, stratify=labeled[target]
    )
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression())
    model.fit(train[features], train[target])
    chances = model.predict_proba(test[features])[:, 1]
    best = chances.argmax()
    chance = chances[best]
    answer = "Yes" if chance >= 0.5 else "No"
    top_count = max(1, len(test) // 10)
    top_group = test.iloc[chances.argsort()[-top_count:]]

    print("WILL THIS CUSTOMER SAY YES IF WE CALL?")
    print(f"Example customer on CSV line {test.index[best]}: {answer}, "
          f"with an estimated {chance:.0%} chance of saying yes.")
    print(f"This customer ranked first among {len(test):,} customers held out for testing. "
          "For a limited call budget, start with the highest estimated chances.")
    print(f"Among the {top_count} highest-ranked test customers, "
          f"{top_group[target].mean():.0%} said yes on record, "
          f"compared with {test[target].mean():.0%} across the whole test group.")
    print("The estimate assumes similar campaigns and uses shopping and campaign history "
          "assumed to be available before the call.")


def guess_purchases(customers):
    channels = {
        "NUMSTOREPURCHASES": "In store",
        "NUMWEBPURCHASES": "Online",
        "NUMCATALOGPURCHASES": "By catalog",
    }
    targets = list(channels)
    features = ["AGE", "INCOME", "KIDHOME", "TEENHOME"]
    train, test = train_test_split(
        customers.dropna(subset=targets), test_size=0.2, random_state=42
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=100, min_samples_leaf=15, random_state=42),
    )
    model.fit(train[features], train[targets])
    estimates = model.predict(test[features])
    errors = mean_absolute_error(test[targets], estimates, multioutput="raw_values")
    profile = test.iloc[0]

    print("\nHOW OFTEN WILL A NEW SIGN-UP SHOP?")
    print(f"Example sign-up profile from CSV line {profile.name}. "
          "The estimate uses only age, income, and the number of kids and teens at home.")
    for channel, estimate, error in zip(channels.values(), estimates[0], errors):
        print(f"{channel}: about {estimate:.1f} purchases "
              f"(average test error of {error:.1f} purchases).")
    print("These totals use the same reporting window as the CSV, "
          "which does not specify the length of that window.")


def main():
    customers = load_customers()
    guess_response(customers)
    guess_purchases(customers)


if __name__ == "__main__":
    main()
