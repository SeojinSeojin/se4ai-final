"""Estimate campaign response and purchases by channel for Sam."""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE, TENURE

SIGNUP_FIELDS = ["AGE", "INCOME", "KIDHOME", "TEENHOME"]


def guess_response(customers):
    # Only use information assumed to be available before the campaign.
    features = SIGNUP_FIELDS + [TENURE, "RECENCY", "MNTTOTAL"] + CHANNELS
    features += [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
    labeled = customers.dropna(subset=[RESPONSE])
    train, test = train_test_split(
        labeled, test_size=0.25, random_state=42, stratify=labeled[RESPONSE]
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    model.fit(train[features], train[RESPONSE])
    chances = pd.Series(model.predict_proba(test[features])[:, 1], index=test.index)
    first_call = chances.idxmax()
    chance = chances.loc[first_call]
    guess = "yes" if chance >= 0.5 else "no"
    estimate = "over 99%" if chance > 0.99 else f"{chance:.0%}"
    top_calls = chances.nlargest(max(1, len(test) // 5)).index
    auc = roc_auc_score(test[RESPONSE], chances)

    print("Will this customer say yes to the next campaign?")
    print(f"  Example customer (CSV line {first_call + 2}) — {guess}, "
          f"with an estimated chance of saying yes of {estimate}.")
    print("  If phone slots are limited, start with customers with the highest estimated chances.")
    print(f"  Among customers set aside for testing, {test.loc[top_calls, RESPONSE].mean():.0%} "
          f"of the top fifth said yes, versus {test[RESPONSE].mean():.0%} overall.")
    print(f"  The model ranked a customer who said yes above one who said no "
          f"{auc:.0%} of the time in testing.")


def guess_purchases(customers):
    train, test = train_test_split(
        customers.dropna(subset=CHANNELS), test_size=0.25, random_state=42
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=100, min_samples_leaf=15, random_state=42),
    )
    model.fit(train[SIGNUP_FIELDS], train[CHANNELS])
    example = pd.DataFrame([[45, 55000, 1, 0]], columns=SIGNUP_FIELDS)
    estimates = dict(zip(CHANNELS, model.predict(example)[0]))
    errors = dict(zip(CHANNELS, mean_absolute_error(
        test[CHANNELS], model.predict(test[SIGNUP_FIELDS]), multioutput="raw_values"
    )))

    print("\nHow often might a new sign-up shop with us?")
    print("  Example sign-up — age 45, income 55,000, one child and no teenagers.")
    for name, column in [
        ("In store", "NUMSTOREPURCHASES+"),
        ("Online", "NUMWEBPURCHASES+"),
        ("By catalog", "NUMCATALOGPURCHASES+"),
    ]:
        print(f"  {name} — about {estimates[column]:.1f} purchases "
              f"(off by {errors[column]:.1f} purchases on average in testing).")
    print("  These estimates use the historical purchase counts as recorded. "
          "The file supplies no common counting period for a monthly or annual forecast.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    guess_response(customers)
    guess_purchases(customers)


if __name__ == "__main__":
    main()
