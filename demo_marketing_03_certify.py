"""Check two customer segment claims against the retailer's recorded behavior."""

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
SEED = 42
SHOPPING_COLUMNS = [
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS", "MNTGOLDPRODS", "NUMDEALSPURCHASES+",
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
]
SHOPPING_EXAMPLES = {
    "MNTMEATPRODUCTS": "Meat spending",
    "MNTWINES": "Wine spending",
    "NUMDEALSPURCHASES+": "Purchases using deals",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "In-store purchases",
}


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for column in customers.columns:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column])
    return customers.drop_duplicates()


def report_teen_shopping(customers):
    known = customers.dropna(subset=["TEENHOME"])
    with_teen = known["TEENHOME"].gt(0)
    shopping = known[SHOPPING_COLUMNS]
    train_x, test_x, train_y, test_y = train_test_split(
        shopping, with_teen, test_size=0.30, stratify=with_teen,
        random_state=SEED,
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    model.fit(train_x, train_y)
    scores = model.predict_proba(test_x)[:, 1]

    def ranking_accuracy(teen_scores, other_scores):
        labels = np.repeat([True, False], [len(teen_scores), len(other_scores)])
        return roc_auc_score(labels, np.concatenate([teen_scores, other_scores]))

    teen_scores, other_scores = scores[test_y], scores[~test_y]
    accuracy = ranking_accuracy(teen_scores, other_scores)
    interval = bootstrap(
        (teen_scores, other_scores), ranking_accuracy, n_resamples=2000,
        method="percentile", random_state=SEED,
    ).confidence_interval

    print("\nDo households with teenagers shop differently?")
    if interval.low > 0.5:
        print("Yes. Their shopping patterns differ in these records.")
    else:
        print("The shopping patterns do not clearly distinguish the two groups.")
    print(
        f"Using only shopping history, the model ranked the household with a teen "
        f"higher in {accuracy:.0%} of unlike pairs from {len(test_y):,} held-out "
        f"records (95% interval {interval.low:.0%} to {interval.high:.0%}; chance is 50%)."
    )
    print(f"Average per record ({with_teen.sum():,} with a teen, {(~with_teen).sum():,} without):")
    for column, label in SHOPPING_EXAMPLES.items():
        print(f"  {label}: {shopping.loc[with_teen, column].mean():,.1f} with a teen "
              f"vs {shopping.loc[~with_teen, column].mean():,.1f} without.")


def report_wine_response(customers):
    eligible = customers.dropna(subset=["MNTWINES"])
    cutoff = eligible["MNTWINES"].quantile(0.75)
    big_buyer = eligible["MNTWINES"].ge(cutoff)

    print("\nDo big wine buyers respond to campaigns more often?")
    print(f"Big wine buyers are the top quarter by recorded wine spending "
          f"(at least {cutoff:,.1f} in the data's spending units, including ties).")

    previous = eligible[[f"ACCEPTEDCMP{i}" for i in range(1, 6)]]
    accepted_any = previous.eq(1).any(axis=1)
    prior_response = accepted_any.where(accepted_any | previous.notna().all(axis=1))
    for label, response in [
        ("Latest campaign", eligible["RESPONSE+"]),
        ("Accepted at least one of five earlier campaigns", prior_response),
    ]:
        high = response[big_buyer].dropna().to_numpy(dtype=float)
        rest = response[~big_buyer].dropna().to_numpy(dtype=float)

        def rate_gap(high, rest, axis):
            return high.mean(axis=axis) - rest.mean(axis=axis)

        gap = rate_gap(high, rest, axis=0)
        interval = bootstrap(
            (high, rest), rate_gap, n_resamples=5000, batch=200,
            method="percentile", random_state=SEED,
        ).confidence_interval
        print(f"  {label}: {high.mean():.1%} of {len(high):,} big wine buyers "
              f"vs {rest.mean():.1%} of {len(rest):,} other buyers.")
        print(f"    Difference: {gap * 100:+.1f} percentage points "
              f"(95% interval {interval.low * 100:+.1f} to {interval.high * 100:+.1f}).")
        if label == "Latest campaign":
            latest_higher = interval.low > 0
    if latest_higher:
        print("Yes for the latest campaign. Big wine buyers responded more often.")
    else:
        print("The latest campaign does not clearly show a higher response rate.")
    print("These rates describe past responses. The extra sales from mailing or "
          "calling either group would require a comparison with customers who received no contact.")


def main():
    customers = load_customers()
    print(f"Marketing customer analysis | {len(customers):,} distinct records "
          "(identical rows counted once)")
    report_teen_shopping(customers)
    report_wine_response(customers)


if __name__ == "__main__":
    main()
