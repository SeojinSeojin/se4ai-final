"""Find the closest observed customer comparisons for two marketing questions."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
DEALS = "NUMDEALSPURCHASES+"
CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
PROFILE = {
    "AGE": "age in years",
    "INCOME": "income",
    "KIDHOME": "young children at home",
    "TEENHOME": "teens at home",
    "CUSTOMER_DAYS+": "days as a customer",
    "RECENCY": "days since last purchase",
    "orders": "total purchases",
}
PAST_OFFERS = "ACCEPTEDCMPOVERALL"


def load_customers():
    headers = pd.read_csv(DATA, nrows=0).columns
    columns = [name for name in headers if not name.endswith("X")]
    return pd.read_csv(
        DATA,
        usecols=columns,
        dtype={name: float if name[0].isupper() else "string" for name in columns},
        na_values="?",
    )


def compare(customers, source, reference, observations, *, response_defines_groups=False):
    """Pair each source customer with their nearest observed comparison."""
    left, right = customers.loc[source], customers.loc[reference]
    print(f"Matching {len(left):,} customers against {len(right):,} comparison customers.")
    if left.empty or right.empty:
        print("There are too few records for this comparison.")
        return

    profiles = customers.loc[source | reference, list(PROFILE)].dropna(axis=1, how="all")
    transform = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    profiles = pd.DataFrame(transform.fit_transform(profiles), index=profiles.index)
    neighbors = NearestNeighbors(n_neighbors=1, metric="manhattan")
    neighbors.fit(profiles.loc[right.index])
    distances, positions = neighbors.kneighbors(profiles.loc[left.index])
    matched = right.iloc[positions[:, 0]].set_axis(left.index)

    closest = distances[:, 0].argmin()
    a, b = left.iloc[closest], matched.iloc[closest]
    print(f"Closest observed pair (CSV lines {a.name + 2} and "
          f"{right.index[positions[closest, 0]] + 2}, in that order).")
    for field, label in {**PROFILE, **observations}.items():
        print(f"  {label}: {display(field, a[field])} vs {display(field, b[field])}")

    print("Across all matched pairs, the median comparison-customer difference was:")
    for field, label in observations.items():
        if field == RESPONSE:
            if response_defines_groups:
                continue
            known = left[field].notna() & matched[field].notna()
            if known.any():
                print(f"  Latest offer response: {left.loc[known, field].mean():.1%} vs "
                      f"{matched.loc[known, field].mean():.1%} across matched pairs.")
            continue
        delta = (matched[field] - left[field]).median()
        if pd.isna(delta):
            print(f"  {label}: unavailable")
        elif field == "deal share":
            print(f"  {label}: {delta * 100:+.1f} percentage points")
        else:
            print(f"  {label}: {delta:+,.1f}")


def display(field, value):
    if pd.isna(value):
        return "unknown"
    if field == RESPONSE:
        return "yes" if value == 1 else "no"
    if field == "deal share":
        return f"{value:.1%}"
    return f"{value:,.0f}"


def main():
    customers = load_customers()
    customers["orders"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    valid = customers["orders"].gt(0) & customers[DEALS].between(0, customers["orders"])
    customers["deal share"] = customers[DEALS].where(valid) / customers["orders"].where(valid)

    print("The closest match minimizes the total gap across age, income, household, "
          "customer tenure, purchase recency and order count, after putting each "
          "measure on the same scale. A comparison customer can match more than once.")
    print("\n1. Customers who last bought more than 60 days ago")
    lapsed = customers["RECENCY"].gt(60)
    responded = customers[RESPONSE].eq(1)
    known = lapsed & customers[RESPONSE].isin([0, 1])
    print(f"{(lapsed & responded).sum():,} of {known.sum():,} customers with a known "
          "outcome accepted the latest offer.")
    print("Each lapsed nonresponder is matched to a lapsed customer who accepted it.")
    compare(customers, lapsed & customers[RESPONSE].eq(0), lapsed & responded, {
        RESPONSE: "accepted the latest offer",
        PAST_OFFERS: "earlier offers accepted",
        "NUMWEBVISITSMONTH+": "monthly website visits",
        "deal share": "share of purchases on a deal",
    }, response_defines_groups=True)

    print("\n2. Customers who mostly buy on discount")
    print("Deal share uses deal purchases divided by online, catalog and store "
          "purchases combined. Over half means mostly on deals. Under half is "
          "the proxy for mostly full price. Exact ties and invalid shares are left out.")
    compare(customers, customers["deal share"].gt(0.5), customers["deal share"].lt(0.5), {
        DEALS: "purchases on a deal",
        "deal share": "share of purchases on a deal",
        "NUMWEBVISITSMONTH+": "monthly website visits",
        PAST_OFFERS: "earlier offers accepted",
        RESPONSE: "accepted the latest offer",
    })
    print("\nThese are differences observed in past customers. The comparisons "
          "cannot tell us which contact or offer would change future behavior.")


if __name__ == "__main__":
    main()
