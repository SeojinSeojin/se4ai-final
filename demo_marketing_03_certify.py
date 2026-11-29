"""Compare shopping habits and campaign response in the retailer's customer data."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTTOTAL": "Total recorded spend",
    "MNTWINES": "Wine spend",
    "NUMDEALSPURCHASES+": "Purchases on deals",
    "NUMWEBPURCHASES+": "Web purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "Store purchases",
}


def compare_shopping(customers):
    shopping = customers.dropna(subset=["TEENHOME"])
    habits = shopping[list(SHOPPING)]
    has_teen = shopping["TEENHOME"].gt(0)
    train, test, train_teen, test_teen = train_test_split(
        habits, has_teen, test_size=0.30, stratify=has_teen, random_state=42
    )
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())
    model.fit(train, train_teen)
    auc = roc_auc_score(test_teen, model.predict_proba(test)[:, 1])

    print("\nDo families with teenagers shop differently?")
    print("Yes. In these records they spent less overall, used more deals,")
    print("and bought more often online. Average wine spend was similar.")
    print(f"{'Average per customer':<27} {'With teens':>12} {'Without teens':>15}")
    for column, label in SHOPPING.items():
        print(f"{label:<27} {habits.loc[has_teen, column].mean():>12.1f}"
              f" {habits.loc[~has_teen, column].mean():>15.1f}")
    print(f"A model using only these shopping measures ranked the teen household")
    print(f"higher in about {auc:.0%} of teen/non-teen pairs in a held-out sample.")
    print(f"The comparison covers {has_teen.sum():,} customers with teens and "
          f"{(~has_teen).sum():,} without teens, including homes without children.")


def mean_gap(high, other, axis):
    return np.mean(high, axis=axis) - np.mean(other, axis=axis)


def compare_response(customers):
    wine = customers.dropna(subset=["MNTWINES"])
    cutoff = wine["MNTWINES"].quantile(0.75)
    big_buyer = wine["MNTWINES"].ge(cutoff)

    print("\nDo big wine buyers respond more to campaigns?")
    print(f"Yes, in these records. Big wine buyers spent {cutoff:g} or more on wine,")
    print("the cutoff for the top quarter of recorded wine spend.")

    outcomes = {
        "RESPONSE+": "Most recent campaign",
        "ACCEPTEDCMPOVERALL": "Accepted at least one of five earlier campaigns",
    }
    for column, label in outcomes.items():
        high = wine.loc[big_buyer, column].dropna().gt(0).to_numpy(dtype=float)
        other = wine.loc[~big_buyer, column].dropna().gt(0).to_numpy(dtype=float)
        print(f"{label}")
        print(f"  Big wine buyers {high.mean():.1%} ({int(high.sum()):,}/{len(high):,})"
              f"  |  Everyone else {other.mean():.1%} ({int(other.sum()):,}/{len(other):,})")
        if column == "RESPONSE+":
            interval = bootstrap(
                (high, other), mean_gap, method="percentile", n_resamples=5000,
                batch=250, random_state=42,
            ).confidence_interval
            gap = mean_gap(high, other, axis=0)
            print(f"  A gap of {100 * gap:.1f} percentage points "
                  f"(95% bootstrap interval {100 * interval.low:.1f} to "
                  f"{100 * interval.high:.1f}).")

    print("Big wine buyers are a sensible group to test first with a limited budget.")
    print("These records show who responded historically. A randomized contact test")
    print("can measure how many extra responses mail or phone outreach generates.")


def main():
    records = pd.read_csv(DATA, na_values="?")
    customers = records.drop_duplicates()
    print(f"Marketing analysis based on {len(customers):,} distinct customer records.")
    print(f"Counted {len(records) - len(customers):,} repeated rows only once "
          "because the file has no customer ID.")
    compare_shopping(customers)
    compare_response(customers)


if __name__ == "__main__":
    main()
