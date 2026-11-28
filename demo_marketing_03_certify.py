"""Check two marketing claims against the historical customer records."""

from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
# Two prespecified questions share a 5% false-positive budget.
SIGNIFICANCE = 0.05 / 2
SHOPPING = {
    "MNTWINES": "Wine spend",
    "MNTFRUITS": "Fruit spend",
    "MNTMEATPRODUCTS": "Meat spend",
    "MNTFISHPRODUCTS": "Fish spend",
    "MNTSWEETPRODUCTS": "Sweet products spend",
    "MNTGOLDPRODS": "Gold products spend",
    "NUMDEALSPURCHASES+": "Deal purchases",
    "NUMWEBPURCHASES+": "Web purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "Store purchases",
    "NUMWEBVISITSMONTH+": "Web visits per month",
}


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for column in customers:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column])
    return customers


def report_teen_shopping(customers):
    observed = customers.dropna(subset=["TEENHOME"])
    teen_at_home = observed["TEENHOME"].gt(0)
    shopping = observed[list(SHOPPING)]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(solver="liblinear", random_state=42),
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc, _, p_value = permutation_test_score(
        model, shopping, teen_at_home, cv=folds, scoring="roc_auc",
        n_permutations=499, random_state=42,
    )

    print("Do households with teenagers shop differently?")
    if p_value < SIGNIFICANCE:
        print("Yes. Shopping patterns differed between customers with and without teens at home.")
    else:
        print("The data did not clearly distinguish the two groups by how they shop.")
    print(
        f"A model using shopping records ranked a customer with teens above one "
        f"without teens about {auc:.0%} of the time on held-out data "
        f"(50% is chance, p = {p_value:.3f})."
    )
    means = shopping.groupby(teen_at_home).mean()
    print(f"Customer averages ({teen_at_home.sum():,} with teens, "
          f"{(~teen_at_home).sum():,} without):")
    print(f"  {'Measure':<25} {'With teens':>12} {'Without teens':>14}")
    for column, label in SHOPPING.items():
        print(f"  {label:<25} {means.loc[True, column]:>12.1f} "
              f"{means.loc[False, column]:>14.1f}")


def report_wine_response(customers):
    wine = customers["MNTWINES"]
    cutoff = wine.quantile(0.75)
    observed = customers.dropna(subset=["MNTWINES", "RESPONSE+"])
    big_buyers = observed["MNTWINES"].ge(cutoff)
    response = observed["RESPONSE+"].eq(1)
    counts = pd.crosstab(big_buyers, response).reindex(
        index=[True, False], columns=[True, False], fill_value=0,
    )
    _, p_value = fisher_exact(counts.to_numpy(), alternative="greater")
    big_total, other_total = counts.sum(axis=1).to_numpy()
    big_responders, other_responders = counts[True].to_numpy()
    big_rate = big_responders / big_total
    other_rate = other_responders / other_total

    print("\nDo big wine buyers respond more than everyone else?")
    if p_value < SIGNIFICANCE:
        print("Yes. Big wine buyers responded more often to the latest campaign.")
    else:
        print("The data did not establish that big wine buyers respond more often.")
    print(f"Big wine buyers spent at least {cutoff:,.2f} on wine "
          "(the top quarter by recorded spend, including ties at the cutoff).")
    print(f"  Big wine buyers: {big_rate:.1%} ({big_responders:,} of {big_total:,})")
    print(f"  Everyone else:   {other_rate:.1%} ({other_responders:,} of {other_total:,})")
    print(f"  Difference:     {(big_rate - other_rate) * 100:+.1f} percentage points "
          f"(p = {p_value:.3g})")
    print("These records show who responded. A randomized holdout would be needed "
          "to measure how many extra responses outreach generates.")


def main():
    customers = load_customers()
    unique_customers = customers.drop_duplicates()
    print(f"Analyzed {len(unique_customers):,} distinct customer records. "
          f"Counted {len(customers) - len(unique_customers):,} repeated rows only once.\n")
    customers = unique_customers
    report_teen_shopping(customers)
    report_wine_response(customers)


if __name__ == "__main__":
    main()
