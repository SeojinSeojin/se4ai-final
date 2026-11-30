"""Compare each target customer with the closest observed customer in a reference group."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = {
    "AGE": "age in years",
    "INCOME": "household income",
    "KIDHOME": "children at home",
    "TEENHOME": "teenagers at home",
    "CUSTOMER_DAYS+": "days as a customer",
    "MNTTOTAL": "total recorded spend",
    "NUMWEBVISITSMONTH+": "monthly website visits",
}


def closest_matches(data, target, reference):
    """Find a reference customer for each target, allowing reference reuse."""
    profile = data[list(PROFILE)]
    transform = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
    transform.fit(profile.loc[target | reference])
    neighbors = NearestNeighbors(n_neighbors=1, metric="manhattan")
    neighbors.fit(transform.transform(profile.loc[reference]))
    distances, positions = neighbors.kneighbors(transform.transform(profile.loc[target]))
    targets = data.loc[target].reset_index(drop=True)
    matches = data.loc[reference].iloc[positions[:, 0]].reset_index(drop=True)
    best = distances[:, 0].argmin()
    print(f"Matched {len(targets):,} customers against {reference.sum():,} possible peers.")
    print("Similarity uses age, income, children and teenagers at home, time as a")
    print("customer, total spend and website visits. Each field is scaled by its typical spread.")
    print("Smallest combined profile difference, target → peer")
    differences = []
    for column, label in PROFILE.items():
        before, after = targets.at[best, column], matches.at[best, column]
        if pd.isna(before) or pd.isna(after) or before != after:
            differences.append(f"{label} {show(before)} → {show(after)}")
    print("  " + (", ".join(differences) if differences else "All matching fields agree."))
    return targets, matches, best


def show(value):
    return "unknown" if pd.isna(value) else f"{value:,.0f}"


def main():
    data = pd.read_csv(DATA, na_values="?")
    lapsed = data["RECENCY"].gt(60)
    print("Customers who last bought more than 60 days ago")
    targets, peers, best = closest_matches(
        data, lapsed & data["RESPONSE+"].eq(0), lapsed & data["RESPONSE+"].eq(1)
    )
    print(f"  Days since purchase {show(targets.at[best, 'RECENCY'])} → "
          f"{show(peers.at[best, 'RECENCY'])}. Only the peer accepted the latest campaign.")
    prior_campaigns = ["ACCEPTEDCMP" + str(number) for number in range(1, 6)]
    for label, group in [("Nonresponders", targets), ("Matched responders", peers)]:
        history = group[prior_campaigns].dropna()
        if len(history):
            rate = history.eq(1).any(axis=1).mean()
            print(f"  {label} who accepted at least one earlier campaign: {rate:.1%}.")

    print("\nCustomers who buy mostly on discount")
    channels = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
    total = data[channels].sum(axis=1, min_count=len(channels))
    deals = data["NUMDEALSPURCHASES+"]
    valid = total.gt(0) & deals.between(0, total)
    data["discount_share"] = deals.div(total.where(valid))
    share = data["discount_share"]
    targets, peers, best = closest_matches(data, share.gt(0.5), share.lt(0.5))
    print(f"  Purchases on discount {targets.at[best, 'discount_share']:.1%} → "
          f"{peers.at[best, 'discount_share']:.1%}.")
    gap = np.median(targets["discount_share"] - peers["discount_share"])
    print(f"  Across all matched pairs, the median gap was {gap * 100:.1f} percentage points.")
    print("  Full-price purchases are estimated from purchases without a recorded deal.")
    print("  A 50/50 split, missing counts and inconsistent totals are excluded.")
    print("\nThese comparisons describe past behavior. A controlled outreach test would")
    print("show whether calling or mailing similar customers changes what they do.")


if __name__ == "__main__":
    main()
