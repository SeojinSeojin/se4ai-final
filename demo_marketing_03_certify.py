"""Check two customer segmentation claims using the retailer's campaign data."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SEED = 42
SHOPPING = {
    "MNTTOTAL": "total recorded spend",
    "MNTWINES": "wine spend",
    "NUMDEALSPURCHASES+": "purchases on deals",
    "NUMWEBPURCHASES+": "web purchases",
    "NUMCATALOGPURCHASES+": "catalog purchases",
    "NUMSTOREPURCHASES+": "store purchases",
}
PAST_CAMPAIGNS = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for column in customers.columns:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column])
    return customers


def compare_shopping(customers):
    known = customers.dropna(subset=["TEENHOME"])
    has_teen = known["TEENHOME"].gt(0)
    shopping = known[list(SHOPPING)]
    model = HistGradientBoostingClassifier(max_iter=100, random_state=SEED)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    predictions = cross_val_predict(
        model, shopping, has_teen, cv=folds, method="predict_proba"
    )[:, 1]
    auc = roc_auc_score(has_teen, predictions)

    print("Do households with teenagers shop differently?")
    print(f"Yes. Average shopping activity differs across the two groups "
          f"({has_teen.sum():,} with teens, {(~has_teen).sum():,} without).")
    averages = shopping.groupby(has_teen).mean()
    for column, label in SHOPPING.items():
        print(f"  {label.capitalize()}: {averages.loc[True, column]:,.1f} with teens "
              f"vs {averages.loc[False, column]:,.1f} without.")
    print(f"  Using shopping activity alone, the model ranked a household with teens "
          f"above one without in about {auc:.0%} of pairs. Each customer's score came "
          "from a model trained on other customers. Chance is 50%.")
    print("  The groups also differ in other ways, so these figures cannot isolate "
          "the effect of having teenagers.")


def report_response(label, response, big_buyer, rng):
    big = response[big_buyer].dropna()
    rest = response[~big_buyer].dropna()
    # For binary outcomes, binomial draws resample each group's observed rate.
    gaps = (
        rng.binomial(len(big), big.mean(), size=20_000) / len(big)
        - rng.binomial(len(rest), rest.mean(), size=20_000) / len(rest)
    )
    low, high = np.quantile(gaps, [0.025, 0.975]) * 100
    gap = (big.mean() - rest.mean()) * 100
    print(f"  {label}: {big.mean():.1%} of {len(big):,} big wine buyers "
          f"vs {rest.mean():.1%} of {len(rest):,} other buyers.")
    print(f"  Difference: {gap:+.1f} percentage points "
          f"(95% bootstrap interval {low:+.1f} to {high:+.1f}).")
    return low


def compare_campaigns(customers):
    known = customers.dropna(subset=["MNTWINES", "RESPONSE+"])
    training, holdout = train_test_split(
        known, test_size=0.4, stratify=known["RESPONSE+"], random_state=SEED
    )
    cutoff = training["MNTWINES"].quantile(0.75)
    big_buyer = holdout["MNTWINES"].ge(cutoff)
    past = holdout[PAST_CAMPAIGNS]
    accepted_any = past.eq(1).any(axis=1)
    past_response = accepted_any.where(accepted_any | past.notna().all(axis=1))
    rng = np.random.default_rng(SEED)

    print("\nDo big wine buyers respond to campaigns more often?")
    print(f"  Big wine buyers spent at least {cutoff:,.1f} in the recorded period, "
          "the top-quarter cutoff in the training sample. Rates below use "
          "a separate set of customers.")
    latest_low = report_response("Latest campaign", holdout["RESPONSE+"], big_buyer, rng)
    past_low = report_response("Accepted at least one of five earlier campaigns",
                               past_response, big_buyer, rng)
    if latest_low > 0 and past_low > 0:
        print("  Yes. Big wine buyers responded more often in both comparisons.")
    else:
        print("  The data do not establish a higher response rate in both comparisons.")
    print("  Big wine buyers are a candidate for a mail or phone test. A randomly "
          "selected no-contact group would show how many extra responses the contact earns.")


def main():
    customers = load_customers()
    compare_shopping(customers)
    compare_campaigns(customers)


if __name__ == "__main__":
    main()
