"""Check two customer segments using the retailer's historical records."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTWINES": "Wine spend",
    "MNTFRUITS": "Fruit spend",
    "MNTMEATPRODUCTS": "Meat spend",
    "MNTFISHPRODUCTS": "Fish spend",
    "MNTSWEETPRODUCTS": "Sweets spend",
    "MNTGOLDPRODS": "Gold products spend",
    "NUMDEALSPURCHASES+": "Purchases made with a deal",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "In-store purchases",
}
SEED = 42
SIGNIFICANCE = 0.05


def read_customers():
    customers = pd.read_csv(DATA_PATH, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name])
    return customers


def compare_teen_households(customers):
    labeled = customers.dropna(subset=["TEENHOME"])
    shopping = labeled[list(SHOPPING)]
    has_teen = labeled["TEENHOME"].gt(0)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(),
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    auc, _, p_value = permutation_test_score(
        model, shopping, has_teen, cv=folds, scoring="roc_auc",
        n_permutations=199, random_state=SEED,
    )

    print("\nDo households with teenagers shop differently?")
    if p_value < SIGNIFICANCE:
        print("Yes. Their shopping habits are measurably different in these records.")
    else:
        print("The shopping records do not show a clear difference between the groups.")
    print(
        f"Using shopping habits alone, the model gave the household with teens a "
        f"higher score about {auc:.0%} of the time when comparing one household from each "
        f"group on data held out from training (50% is chance, p = {p_value:.3f})."
    )
    print(f"Averages for {has_teen.sum():,} with teens and {(~has_teen).sum():,} without:")
    for name in (
        "MNTMEATPRODUCTS", "MNTWINES", "NUMDEALSPURCHASES+",
        "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
    ):
        with_teens = shopping.loc[has_teen, name].mean()
        without_teens = shopping.loc[~has_teen, name].mean()
        print(f"  {SHOPPING[name]}: {with_teens:.1f} vs. {without_teens:.1f}")


def compare_wine_buyers(customers):
    wine_spend = customers["MNTWINES"]
    cutoff = wine_spend.quantile(0.75)
    known = customers.dropna(subset=["MNTWINES", "RESPONSE+"])
    big_buyer = known["MNTWINES"].ge(cutoff)
    response = known["RESPONSE+"].eq(1)
    top = response[big_buyer]
    rest = response[~big_buyer]
    table = [[top.sum(), (~top).sum()], [rest.sum(), (~rest).sum()]]
    _, p_value = fisher_exact(table)
    gap = top.mean() - rest.mean()

    # Resampling binary responses is equivalent to binomial draws at the observed rate.
    rng = np.random.default_rng(SEED)
    top_rates = rng.binomial(len(top), top.mean(), size=10_000) / len(top)
    rest_rates = rng.binomial(len(rest), rest.mean(), size=10_000) / len(rest)
    low, high = np.quantile(top_rates - rest_rates, [0.025, 0.975])

    print("\nDo big wine buyers respond more than everyone else?")
    if gap > 0 and p_value < SIGNIFICANCE:
        print("Yes. High wine spenders responded more often to the latest recorded campaign.")
    else:
        print("The latest recorded campaign does not give clear evidence of a higher response rate.")
    print(f"Big wine buyers are the top quarter by wine spend, including ties at {cutoff:,.1f}.")
    print(f"  Big wine buyers: {top.mean():.1%} ({top.sum():,} of {len(top):,})")
    print(f"  Everyone else:   {rest.mean():.1%} ({rest.sum():,} of {len(rest):,})")
    print(
        f"  Difference: {gap * 100:+.1f} percentage points "
        f"(95% confidence interval {low * 100:+.1f} to {high * 100:+.1f}, "
        f"p = {p_value:.2g})."
    )
    earlier = customers.dropna(subset=["MNTWINES", "ACCEPTEDCMPOVERALL"])
    earlier_big_buyer = earlier["MNTWINES"].ge(cutoff)
    accepted_any = earlier["ACCEPTEDCMPOVERALL"].gt(0)
    print(
        f"  Accepted at least one earlier campaign: "
        f"{accepted_any[earlier_big_buyer].mean():.1%} of big wine buyers vs. "
        f"{accepted_any[~earlier_big_buyer].mean():.1%} of everyone else."
    )


def main():
    records = read_customers()
    customers = records.drop_duplicates()
    print(
        f"Analyzed {len(customers):,} customer records after counting "
        f"{len(records) - len(customers):,} exact repeats only once."
    )
    compare_teen_households(customers)
    compare_wine_buyers(customers)
    print(
        "\nThese comparisons describe past behavior. They do not measure how much "
        "sending mail or making calls would increase purchases or retention."
    )


if __name__ == "__main__":
    main()
