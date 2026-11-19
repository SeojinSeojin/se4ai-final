"""Check two marketing claims on customers held out from model fitting."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SHOPPING = {
    "MNTTOTAL": "Total spending",
    "MNTWINES": "Wine spending",
    "NUMDEALSPURCHASES+": "Purchases made with a deal",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "Store purchases",
}


def mean_gap(first, second, rng, alpha=0.05):
    """Return group means and a bootstrap interval for their difference."""
    first = np.asarray(first.dropna(), dtype=float)
    second = np.asarray(second.dropna(), dtype=float)
    first_samples = rng.choice(first, (10_000, len(first))).mean(axis=1)
    second_samples = rng.choice(second, (10_000, len(second))).mean(axis=1)
    low, high = np.quantile(first_samples - second_samples, [alpha / 2, 1 - alpha / 2])
    return first.mean(), second.mean(), low, high


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")
    train, check = train_test_split(customers, test_size=0.4, random_state=42)
    rng = np.random.default_rng(42)

    shopping_train = train.dropna(subset=["TEENHOME"])
    shopping_check = check.dropna(subset=["TEENHOME"])
    teen = shopping_check["TEENHOME"].gt(0)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())
    model.fit(shopping_train[list(SHOPPING)], shopping_train["TEENHOME"].gt(0))
    scores = model.predict_proba(shopping_check[list(SHOPPING)])[:, 1]
    auc = roc_auc_score(teen, scores)

    rows = []
    for column, label in SHOPPING.items():
        first, second, low, high = mean_gap(
            shopping_check.loc[teen, column],
            shopping_check.loc[~teen, column],
            rng,
            alpha=0.05 / len(SHOPPING),
        )
        rows.append((label, first, second, low, high))

    print("Do households with teenagers shop differently?")
    if any(low > 0 or high < 0 for _, _, _, low, high in rows):
        print("Yes, some shopping habits differed in our customer records.")
    else:
        print("The check did not establish a clear difference in these shopping habits.")
    print(f"We checked {teen.sum():,} households with teens and {(~teen).sum():,} without teens.")
    print("Averages per customer, with teens vs. without teens")
    for label, first, second, low, high in rows:
        print(f"  {label}: {first:,.1f} vs. {second:,.1f} "
              f"(gap {first - second:+,.1f}, interval {low:+,.1f} to {high:+,.1f})")
    print("The gap intervals account for looking at six habits together (95% confidence).")
    print(f"A model using these habits ranked a randomly chosen household with teens above "
          f"one without teens about {auc:.0%} of the time on the check sample.")

    cutoff = train["MNTWINES"].quantile(0.75)
    response = check.dropna(subset=["MNTWINES", "RESPONSE+"])
    big = response["MNTWINES"].ge(cutoff)
    first, second, low, high = mean_gap(
        response.loc[big, "RESPONSE+"], response.loc[~big, "RESPONSE+"], rng
    )

    print("\nDo big wine buyers respond to campaigns more than everyone else?")
    if low > 0:
        print("Yes, big wine buyers responded more often to the latest campaign in our records.")
    elif high < 0:
        print("No, big wine buyers responded less often to the latest campaign in our records.")
    else:
        print("The check did not establish that big wine buyers responded more often.")
    print(f"Big wine buyers spent at least {cutoff:,.1f} on wine, the cutoff for roughly "
          "the top quarter of the training sample.")
    print(f"Latest campaign response was {first:.1%} among {big.sum():,} big wine buyers "
          f"and {second:.1%} among {(~big).sum():,} other buyers.")
    print(f"The gap was {100 * (first - second):+.1f} percentage points "
          f"(95% interval {100 * low:+.1f} to {100 * high:+.1f}).")
    print("These comparisons describe past behavior. They cannot tell us how many extra "
          "responses another mailing or phone call would generate.")


if __name__ == "__main__":
    main()
