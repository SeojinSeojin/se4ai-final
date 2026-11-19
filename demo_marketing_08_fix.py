"""Compare each marketing segment with its nearest observed counterparts."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
EARLIER_CAMPAIGNS = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
PROFILE = ["AGE", "INCOME", "KIDHOME", "TEENHOME", "CUSTOMER_DAYS+", "purchases"]


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="raise")

    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    total = customers["purchases"]
    deals = customers["NUMDEALSPURCHASES+"]
    customers["deal_percent"] = deals.div(total.where(total.gt(0) & deals.between(0, total))) * 100
    customers["earlier_accepts"] = customers[EARLIER_CAMPAIGNS].sum(
        axis=1, min_count=len(EARLIER_CAMPAIGNS)
    )
    return customers


def compare(customers, focal, reference, measures):
    cases = customers.loc[focal]
    peers = customers.loc[reference]
    if cases.empty or peers.empty:
        print("There are too few eligible customers to make this comparison.")
        return

    # Fit the distance scale on the eligible comparison group.
    profiles = [name for name in PROFILE if peers[name].notna().any()]
    transform = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
    model = NearestNeighbors(n_neighbors=1).fit(transform.fit_transform(peers[profiles]))
    nearest = model.kneighbors(transform.transform(cases[profiles]), return_distance=False)
    matches = peers.iloc[nearest.ravel()]
    print(f"Matched {len(cases):,} customers to their closest counterparts "
          f"from {len(peers):,} eligible customers. A counterpart can be reused.")

    # Rank individual differences by how consistently they point one way.
    # Ties count toward the denominator, so sparse behaviors do not dominate.
    differences = []
    for column, label in measures.items():
        before = cases[column].to_numpy()
        after = matches[column].to_numpy()
        valid = np.isfinite(before) & np.isfinite(after)
        if valid.any():
            before, after = before[valid], after[valid]
            higher = int((after > before).sum())
            lower = int((after < before).sum())
            differences.append((abs(higher - lower) / len(before), label, before, after,
                                higher, lower))

    if differences:
        _, label, before, after, higher, lower = max(differences, key=lambda item: item[0])
        print(f"The clearest single difference among these close matches was in {label}.")
        print(f"  Average for the group was {before.mean():.1f}, versus {after.mean():.1f} "
              f"for its matches. Across {len(before):,} comparable pairs, the match was "
              f"higher in {higher:,}, lower in {lower:,}, and tied in "
              f"{len(before) - higher - lower:,}.")

    return cases, matches


def main():
    customers = load_customers()
    lapsed = customers["RECENCY"].gt(60)
    responded = customers["RESPONSE+"].eq(1)

    print("Customer comparisons for Sam")
    print("Closest means most similar in age, income, children and teens at home, "
          "time as a customer, and total recorded purchases.")
    print("\n1. Customers who last bought more than 60 days ago")
    print(f"{(lapsed & responded).sum():,} of {lapsed.sum():,} lapsed customers responded "
          "to the recorded campaign.")
    channels = {
        "NUMWEBPURCHASES+": "online purchases",
        "NUMCATALOGPURCHASES+": "catalog purchases",
        "NUMSTOREPURCHASES+": "store purchases",
    }
    compare(
        customers, lapsed & customers["RESPONSE+"].eq(0), lapsed & responded,
        {"RECENCY": "days since the last purchase",
         "earlier_accepts": "the number of earlier campaign offers accepted",
         "deal_percent": "the percentage of purchases made on a deal", **channels},
    )

    print("\n2. Customers who mostly buy on discount")
    share = customers["deal_percent"]
    print("Mostly means more than half. Customers with a 50/50 split or an unusable "
          "purchase count are left out. Purchases without a recorded deal count as full price.")
    result = compare(
        customers, share.gt(50), share.lt(50),
        {**channels, "RECENCY": "days since the last purchase",
         "earlier_accepts": "the number of earlier campaign offers accepted"},
    )
    if result is not None:
        cases, matches = result
        gap = cases["deal_percent"].to_numpy() - matches["deal_percent"].to_numpy()
        print(f"Across these pairs, the typical gap in discount buying was "
              f"{np.median(gap):.1f} percentage points.")

    print("\nThese comparisons describe past behavior. A mailing or phone test would "
          "show whether contacting these customers changes what they do.")


if __name__ == "__main__":
    main()
