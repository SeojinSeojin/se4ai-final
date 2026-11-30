"""Estimate campaign response and shopping frequency from historical customers."""

from pathlib import Path

import pandas as pd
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
SIGNUP_FIELDS = ["AGE", "INCOME", "KIDHOME", "TEENHOME"]


def main():
    customers = pd.read_csv(DATA, na_values="?")
    numeric_fields = [
        name for name in customers if name[0].isupper() and not name.endswith("X")
    ]
    customers[numeric_fields] = customers[numeric_fields].apply(
        pd.to_numeric, errors="raise"
    )
    profile_fields = SIGNUP_FIELDS + [
        name for name in numeric_fields
        if name.startswith(("MARITAL_", "EDUCATION_"))
    ]

    # Use past campaign flags, purchase history, and shopping activity for
    # existing customers. Use only sign-up details to predict shopping counts.
    call_fields = [
        name for name in numeric_fields
        if name != RESPONSE and name not in ("Z_COSTCONTACT", "Z_REVENUE")
    ]
    response_data = customers.dropna(subset=[RESPONSE])
    call_train, call_test = train_test_split(
        response_data, test_size=0.25, random_state=42,
        stratify=response_data[RESPONSE],
    )
    call_model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    call_model.fit(call_train[call_fields], call_train[RESPONSE])
    probabilities = call_model.predict_proba(call_test[call_fields])[:, 1]
    ranked_responses = call_test[RESPONSE].reset_index(drop=True).iloc[
        probabilities.argsort()[::-1]
    ]
    priority_count = max(1, len(call_test) // 10)
    example_probability = probabilities[0]
    answer = "yes" if example_probability >= 0.5 else "no"

    print("Will this customer say yes to the next campaign?")
    print(
        f"  For an example customer held out from training, I'd guess {answer}. "
        f"The estimated chance of a yes is {example_probability:.0%}."
    )
    print(
        f"  In the test group, {ranked_responses.iloc[:priority_count].mean():.0%} "
        "of the highest-ranked tenth said yes, compared with "
        f"{call_test[RESPONSE].mean():.0%} of the full test group."
    )
    print("  If you can only make a limited number of calls, start with the highest scores.")

    targets = list(CHANNELS)
    shopping_data = customers.dropna(subset=targets)
    shop_train, shop_test = train_test_split(
        shopping_data, test_size=0.25, random_state=42,
    )
    shopping_model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=42),
    )
    shopping_model.fit(shop_train[profile_fields], shop_train[targets])
    estimates = shopping_model.predict(shop_test[profile_fields])
    errors = mean_absolute_error(shop_test[targets], estimates, multioutput="raw_values")

    print("\nHow often will a new sign-up shop with us?")
    print("  Using only sign-up details for an example customer held out from training:")
    for channel, estimate, error in zip(CHANNELS.values(), estimates[0], errors):
        print(
            f"  {channel}: about {estimate:.1f} purchases "
            f"(average test error: {error:.1f} purchases)."
        )
    print("  These counts cover the purchase period represented in the data.")
    print("  The CSV does not specify how long that period is.")


if __name__ == "__main__":
    main()
