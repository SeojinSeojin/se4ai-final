"""Compare lapsed and discount-heavy customers with nearby observed peers."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = ["AGE", "INCOME", "KIDHOME", "TEENHOME", "CUSTOMER_DAYS"]
CHANNELS = ["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]


def load_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    customers.columns = customers.columns.str.rstrip("+-")
    for column in customers:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column])
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    customers["deal_share"] = customers["NUMDEALSPURCHASES"].div(
        customers["purchases"].where(customers["purchases"].gt(0))
    )
    return customers


def compare(customers, target, reference, features, describe, measures):
    if not target.any() or not reference.any():
        print("There are too few records with known values to make this comparison.")
        return

    source = customers.loc[target]
    peers = customers.loc[reference]
    # Fit the matching scale on the eligible customers without using the outcome.
    profiles = customers.loc[target | reference, features].dropna(axis=1, how="all")
    if profiles.empty:
        print("These records have no usable profile information for matching.")
        return
    scale = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
    scale.fit(profiles)
    matcher = NearestNeighbors(n_neighbors=1, metric="manhattan")
    matcher.fit(scale.transform(profiles.loc[peers.index]))
    distances, neighbors = matcher.kneighbors(scale.transform(profiles.loc[source.index]))
    matches = peers.iloc[neighbors.ravel()].set_axis(source.index)
    closest = distances.ravel().argmin()

    print(f"Compared {len(source):,} customers with {len(peers):,} eligible peers. "
          f"The closest matches included {len(set(neighbors.ravel())):,} distinct peers.")
    print(f"Closest pair: {describe(source.iloc[closest])} vs. "
          f"{describe(matches.iloc[closest])}.")
    print("  Their profiles (customer vs. peer):")
    for column, label in zip(PROFILE, ["age", "income", "children at home",
                                       "teens at home", "days as a customer"]):
        first, second = source.iloc[closest][column], matches.iloc[closest][column]
        values = ["unknown" if pd.isna(value) else f"{value:,.0f}"
                  for value in (first, second)]
        print(f"    {label}: {values[0]} vs. {values[1]}")
    print("Typical gaps across matches (median of customer minus peer):")
    for column, label, factor in measures:
        differences = (source[column] - matches[column]).dropna() * factor
        if not differences.empty:
            print(f"  {label}: {differences.median():+,.1f}")


def main():
    customers = load_customers()
    print("Each customer is matched to the closest eligible peer by age, income, "
          "children and teens at home, and time as a customer. We scale each "
          "measure by its spread and may reuse a peer. These are historical comparisons.")

    print("\n1. Who still responds after more than 60 days without buying?")
    lapsed = customers["RECENCY"].gt(60)
    compare(
        customers, lapsed & customers["RESPONSE"].eq(0),
        lapsed & customers["RESPONSE"].eq(1), PROFILE + ["RECENCY"],
        lambda row: f"{row['RECENCY']:.0f} days since purchase, "
                    f"{'responded' if row['RESPONSE'] else 'did not respond'}",
        [("RECENCY", "days since last purchase", 1),
         ("purchases", "recorded purchases", 1),
         ("MNTTOTAL", "total spend in recorded currency units", 1)],
    )
    print("  This comparison also matches on days since the last purchase.")

    print("\n2. What separates mostly-discount buyers from mostly-full-price buyers?")
    share = customers["deal_share"]
    print("Deal share is discounted purchases divided by web, catalog and store "
          "purchases combined. The rest are treated as full-price purchases. "
          "Exact 50/50 splits and shares that cannot be calculated are left out.")
    inconsistent = share.gt(1).sum()
    if inconsistent:
        print(f"Excluded {inconsistent:,} records with more discount purchases "
              "than total channel purchases.")
    compare(
        customers, share.gt(0.5) & share.le(1), share.ge(0) & share.lt(0.5), PROFILE,
        lambda row: f"{row['deal_share']:.0%} bought on discount",
        [("deal_share", "discount share in percentage points", 100),
         ("MNTTOTAL", "total spend in recorded currency units", 1)],
    )
    print("  The comparisons show how small the observed profile gaps can be. "
          "They do not estimate who would buy because of a call or mailing.")


if __name__ == "__main__":
    main()
