"""Compare shopping behavior and campaign response in the retailer's customer file."""

from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTWINES": "Wine spend",
    "MNTFRUITS": "Fruit spend",
    "MNTMEATPRODUCTS": "Meat spend",
    "MNTFISHPRODUCTS": "Fish spend",
    "MNTSWEETPRODUCTS": "Sweets spend",
    "MNTGOLDPRODS": "Gold-product spend",
    "NUMDEALSPURCHASES": "Purchases on deal",
    "NUMWEBPURCHASES": "Web purchases",
    "NUMCATALOGPURCHASES": "Catalog purchases",
    "NUMSTOREPURCHASES": "Store purchases",
    "NUMWEBVISITSMONTH": "Monthly website visits",
}


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, [name for name in customers if not name.endswith("X")]]
    for name in customers:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="raise")
    return customers.rename(columns=lambda name: name.rstrip("+-"))


def compare_families(customers):
    household = customers.dropna(subset=["KIDHOME", "TEENHOME"])
    families = household.loc[household["KIDHOME"].gt(0) | household["TEENHOME"].gt(0)]
    has_teen = families["TEENHOME"].gt(0)
    shopping = families[list(SHOPPING)]

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(solver="liblinear"),
    )
    auc, _, p_value = permutation_test_score(
        model,
        shopping,
        has_teen,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_permutations=199,
        random_state=42,
    )

    print("Do families with teenagers shop differently?")
    verdict = "Yes, the shopping records show a difference." if p_value < 0.05 else (
        "The shopping records do not show a clear difference."
    )
    print(verdict)
    print(
        f"Compared {has_teen.sum():,} households with at least one teen with "
        f"{(~has_teen).sum():,} households with younger children only."
    )
    print(
        f"Using shopping habits alone, the model ranked the household with a teen higher "
        f"in about {auc:.0%} of randomly paired households from the two groups in held-out data "
        f"(50% is chance, shuffle-test p = {p_value:.3f})."
    )
    print(f"  {'Average per household':26} {'With teens':>10} {'Younger only':>13}")
    for column, label in SHOPPING.items():
        print(
            f"  {label:26} {shopping.loc[has_teen, column].mean():10.1f} "
            f"{shopping.loc[~has_teen, column].mean():13.1f}"
        )


def compare_campaign_response(customers):
    wine = customers["MNTWINES"]
    cutoff = wine.quantile(0.75)
    eligible = customers.dropna(subset=["MNTWINES", "RESPONSE"])
    big_buyer = eligible["MNTWINES"].ge(cutoff)
    responded = eligible["RESPONSE"].eq(1)
    big_yes = int(responded[big_buyer].sum())
    other_yes = int(responded[~big_buyer].sum())
    big_total = int(big_buyer.sum())
    other_total = int((~big_buyer).sum())
    big_rate = big_yes / big_total
    other_rate = other_yes / other_total
    _, p_value = fisher_exact(
        [[big_yes, big_total - big_yes], [other_yes, other_total - other_yes]]
    )

    print("\nDo big wine buyers respond to campaigns more than everyone else?")
    if big_rate > other_rate and p_value < 0.05:
        print("Yes, big wine buyers responded more often to the latest campaign in this file.")
    elif big_rate < other_rate and p_value < 0.05:
        print("No, big wine buyers responded less often to the latest campaign in this file.")
    else:
        print("The latest campaign in this file gives no clear evidence that big wine buyers respond more often.")
    print(f"Big wine buyers spent at or above the 75th percentile ({cutoff:,.2f} in recorded spend units).")
    print(f"  Big wine buyers        {big_yes:,} of {big_total:,} responded ({big_rate:.1%})")
    print(f"  Other customers        {other_yes:,} of {other_total:,} responded ({other_rate:.1%})")
    print(f"  Response gap           {(big_rate - other_rate) * 100:+.1f} percentage points (p = {p_value:.2g})")
    print("These records show who responded. They cannot tell us how many extra sales a mailing or call would generate.")


def main():
    customers = load_customers()
    compare_families(customers)
    compare_campaign_response(customers)


if __name__ == "__main__":
    main()
