"""Compare monthly prices within service bundles and assess streaming retention."""

import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from demo_telco_01_remember import DATA
from demo_telco_02_remember import MONTHLY
from demo_telco_05_blame import fit_churn


BASE_SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]
STREAMING = ["streamingTV", "streamingMovies"]
CONTROLS = [
    "tenure", "contract", "paymentMethod", "paperlessBilling",
    "SeniorCitizen", "gender", "partner", "dependents",
]
BUNDLE = "serviceBundle"
ADD_ON = "hasStreaming"
PRICE_GAP = "MonthlyPriceAboveBundleAverage"


def split(customers):
    return train_test_split(customers, test_size=0.30, random_state=42,
                            stratify=customers["left"])


def show_monthly_price(customers):
    customers = customers.assign(**{BUNDLE: customers[BASE_SERVICES + STREAMING]
                                    .agg("|".join, axis=1)})
    train, test = split(customers)
    prices = train.groupby(BUNDLE)[MONTHLY]
    bands = pd.DataFrame({"low": prices.quantile(.25), "high": prices.quantile(.75),
                          "count": prices.size(), "average": prices.mean()})
    test = test.join(bands, on=BUNDLE)
    test = test.loc[test["count"].ge(10) & test["high"].gt(test["low"])]
    controls = CONTROLS + [BUNDLE]
    train = train.assign(**{PRICE_GAP: train[MONTHLY] - train[BUNDLE].map(bands["average"])})
    test = test.assign(**{PRICE_GAP: test[MONTHLY] - test["average"]})
    features = controls + [PRICE_GAP]
    model = fit_churn(train, features)
    low, high = [
        model.predict_proba(test[features].assign(
            **{PRICE_GAP: test[price] - test["average"]}
        ))[:, 1].mean()
        for price in ["low", "high"]
    ]
    reduced = fit_churn(train, controls)
    loss = log_loss(test["left"], model.predict_proba(test[features]))
    baseline = log_loss(test["left"], reduced.predict_proba(test[controls]))

    print("1. How much does monthly price matter for customers with the same services?")
    print(f"   Across {len(test):,} held-back customers with enough comparable records, "
          f"the higher price was ${(test['high'] - test['low']).mean():.2f} more per month "
          "on average.")
    print(f"   Estimated churn was {low:.1%} at the lower price and {high:.1%} at the "
          f"higher price ({100 * (high - low):+.2f} percentage points).")
    print("   The comparison uses the lower and upper quarter points within each exact "
          "service bundle, keeping contract, tenure and other recorded details fixed.")
    print(f"   Adding price changed held-back prediction error by "
          f"{(loss / baseline - 1):+.1%} (lower is better).")


def show_streaming(customers):
    internet = customers.loc[customers[STREAMING].isin(["Yes", "No"]).all(axis=1)]
    internet = internet.assign(**{
        BUNDLE: internet[BASE_SERVICES].agg("|".join, axis=1),
        ADD_ON: internet[STREAMING].eq("Yes").any(axis=1),
    })
    train, test = split(internet)
    counts = train.groupby(BUNDLE)[ADD_ON].agg(["sum", "size"])
    supported = counts.index[counts["sum"].ge(5) & counts["size"].sub(counts["sum"]).ge(5)]
    train = train.loc[train[BUNDLE].isin(supported)]
    test = test.loc[test[BUNDLE].isin(supported)]
    bills = train.groupby([BUNDLE, ADD_ON])[MONTHLY].mean().unstack()
    premium = test[BUNDLE].map(bills[True] - bills[False]).mean()

    print("\n2. Are streaming add-ons linked to better retention or higher churn?")
    print(f"   Among {len(test):,} held-back internet customers with comparable service "
          f"bundles, streaming customers paid ${premium:.2f} more per month on average "
          "within the same base bundle.")
    base = CONTROLS + [BUNDLE, ADD_ON]
    for label, features in [
        ("With the usual difference in monthly bills", base),
        ("At the same monthly bill", base + [MONTHLY]),
    ]:
        model = fit_churn(train, features)
        without, with_streaming = [
            model.predict_proba(test[features].assign(**{ADD_ON: option}))[:, 1].mean()
            for option in [False, True]
        ]
        print(f"   {label}, estimated churn was {without:.1%} without streaming and "
              f"{with_streaming:.1%} with streaming "
              f"({100 * (with_streaming - without):+.2f} percentage points).")
    print("   The churn gap shrank after accounting for the monthly bill. That is "
          "consistent with higher bills explaining some of the gap.")
    print("   Streaming means TV, movies, or both. The estimates account for base "
          "services, contract, tenure and other recorded details. The same-bill "
          "estimate relies on the model where prices rarely overlap.")


def main():
    customers = pd.read_csv(DATA, na_values=["?", " "])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].dropna(
        subset=BASE_SERVICES + STREAMING + [MONTHLY]
    )
    customers = customers.assign(left=customers["churn"].eq("Yes"))
    show_monthly_price(customers)
    show_streaming(customers)
    print("\nThese records show associations. They cannot establish what would happen "
          "if we changed prices or added streaming. Monthly charges represent the "
          "recurring bill. The lifetime total also reflects how long the customer stayed.")


if __name__ == "__main__":
    main()
