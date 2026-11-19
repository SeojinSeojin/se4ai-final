"""Check two customer segments against a held-out portion of the retailer's CSV."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


SEED = 42
SPENDING = [
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
]
PURCHASES = [
    "NUMDEALSPURCHASES", "NUMWEBPURCHASES", "NUMCATALOGPURCHASES",
    "NUMSTOREPURCHASES",
]
PAST_CAMPAIGNS = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]


def load_customers(path):
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    customers = customers.rename(columns=lambda name: name.rstrip("+-"))
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name])
    return customers


def bootstrap_rate(values, rng):
    """Resample binary observations within one group."""
    return rng.binomial(len(values), np.mean(values), size=10_000) / len(values)


def check_teen_shopping(train, test, rng):
    train = train.dropna(subset=["TEENHOME"])
    test = test.dropna(subset=["TEENHOME"])
    features = SPENDING + PURCHASES
    has_teen = test["TEENHOME"] > 0
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=300, class_weight="balanced",
                               min_samples_leaf=8, random_state=SEED),
    )
    model.fit(train[features], train["TEENHOME"] > 0)
    predicted = model.predict(test[features])
    correct = predicted == has_teen.to_numpy()
    score = balanced_accuracy_score(has_teen, predicted)
    scores = (bootstrap_rate(correct[has_teen], rng)
              + bootstrap_rate(correct[~has_teen], rng)) / 2
    low, high = np.quantile(scores, [0.025, 0.975])

    print("Do households with teenagers shop differently?")
    if low > 0.5:
        print("Yes. Their spending and purchase habits show a measurable difference.")
    else:
        print("The shopping patterns alone did not establish a clear difference.")
    print(f"Shopping records identified whether a household had teenagers with "
          f"{score:.0%} accuracy when both groups counted equally "
          f"(95% interval {low:.0%} to {high:.0%}, versus 50% for guessing).")
    print(f"  Held-out households: {has_teen.sum()} with teens, "
          f"{(~has_teen).sum()} without teens.")
    print("  Averages per household (with teens / without teens):")
    for name, label in [
        ("MNTWINES", "Wine spending"),
        ("MNTMEATPRODUCTS", "Meat spending"),
        ("NUMDEALSPURCHASES", "Purchases on a deal"),
        ("NUMCATALOGPURCHASES", "Catalog purchases"),
    ]:
        print(f"    {label}: {test.loc[has_teen, name].mean():.1f} / "
              f"{test.loc[~has_teen, name].mean():.1f}")
    print("These are group patterns. They do not establish that teenagers caused them.")


def compare_response(label, outcome, big_wine, rng):
    big = outcome[big_wine].dropna()
    rest = outcome[~big_wine].dropna()
    difference = big.mean() - rest.mean()
    samples = bootstrap_rate(big, rng) - bootstrap_rate(rest, rng)
    low, high = np.quantile(samples, [0.025, 0.975])
    if low > 0:
        conclusion = "Yes, big wine buyers responded more often."
    elif high < 0:
        conclusion = "Big wine buyers responded less often."
    else:
        conclusion = "There was no clear difference in response."
    print(f"  {label}: {conclusion}")
    print(f"    {big.mean():.1%} of {len(big)} big wine buyers vs. "
          f"{rest.mean():.1%} of {len(rest)} other customers.")
    print(f"    Gap: {difference * 100:+.1f} percentage points "
          f"(95% interval {low * 100:+.1f} to {high * 100:+.1f}).")


def check_wine_response(train, test, rng):
    cutoff = train["MNTWINES"].quantile(0.75)
    test = test.dropna(subset=["MNTWINES"])
    big_wine = test["MNTWINES"] >= cutoff
    past = test[PAST_CAMPAIGNS]
    accepted = past.eq(1).any(axis=1)
    past_outcome = accepted.where(accepted | past.notna().all(axis=1))

    print("\nDo big wine buyers respond more often than everyone else?")
    print(f"Big wine buyers spent at least {cutoff:g} on wine, the top-quarter "
          "cutoff from the training customers.")
    compare_response("Latest campaign", test["RESPONSE"], big_wine, rng)
    compare_response("Accepted at least one of five earlier campaigns",
                     past_outcome, big_wine, rng)
    print("These rates describe recorded responses. Measuring how many extra "
          "responses a mailing or call generates would require a comparison "
          "with customers who were randomly left uncontacted.")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    customers = load_customers(path)
    train, test = train_test_split(customers, test_size=0.30, random_state=SEED)
    rng = np.random.default_rng(SEED)
    print("Both comparisons use the same held-out 30% of customer records.\n")
    check_teen_shopping(train, test, rng)
    check_wine_response(train, test, rng)


if __name__ == "__main__":
    main()
