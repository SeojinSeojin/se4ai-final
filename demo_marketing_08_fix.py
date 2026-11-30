"""Describe the closest observed customer comparisons in the marketing data."""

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
    "INCOME": "recorded income",
    "KIDHOME": "children at home",
    "TEENHOME": "teenagers at home",
    "CUSTOMER_DAYS": "days as a customer",
}
SHOPPING = {
    "NUMWEBVISITSMONTH": "website visits per month",
    "MNTWINES": "wine spending",
    "MNTFRUITS": "fruit spending",
    "MNTMEATPRODUCTS": "meat spending",
    "MNTFISHPRODUCTS": "fish spending",
    "MNTSWEETPRODUCTS": "sweets spending",
    "MNTGOLDPRODS": "gold product spending",
}


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    customers.columns = customers.columns.str.rstrip("+-")
    for name in customers:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    return customers


def compare(customers, source_mask, comparison_mask, defining_values, behavior):
    source = customers.loc[source_mask]
    candidates = customers.loc[comparison_mask]
    if source.empty or candidates.empty:
        print("There are too few eligible customers to make this comparison.")
        return

    fields = [name for name in PROFILE if candidates[name].notna().any()]
    if not fields:
        print("There is no usable customer profile information for matching.")
        return

    # Manhattan distance adds differences after scaling each field by its
    # typical spread. Median imputation keeps partially recorded profiles.
    transform = make_pipeline(SimpleImputer(strategy="median"), RobustScaler())
    candidate_profiles = transform.fit_transform(candidates[fields])
    neighbors = NearestNeighbors(n_neighbors=1, metric="manhattan")
    neighbors.fit(candidate_profiles)
    distances, positions = neighbors.kneighbors(transform.transform(source[fields]))
    matched = candidates.iloc[positions.ravel()]
    closest = int(distances.argmin())

    print(
        f"Matched {len(source):,} customers to their closest profiles among "
        f"{len(candidates):,} comparison customers ({matched.index.nunique():,} "
        "distinct matches)."
    )
    first, second = source.iloc[closest], matched.iloc[closest]
    differences = []
    for field in fields:
        left, right = first[field], second[field]
        if pd.isna(left) or pd.isna(right):
            differences.append(f"{PROFILE[field]} missing")
        elif left != right:
            differences.append(f"{PROFILE[field]} {left:,.0f} vs. {right:,.0f}")
    detail = ", ".join(differences) if differences else "identical on the matching fields"
    print(f"Closest pair in the data: {detail}.")
    for label, values, unit in defining_values:
        left, right = values.loc[[first.name, second.name]]
        left_median = values.loc[source.index].median()
        right_median = values.loc[matched.index].median()
        print(
            f"  {label}: {left:g}{unit} vs. {right:g}{unit} in that pair; "
            f"{left_median:g}{unit} vs. {right_median:g}{unit} across the matched groups "
            "(medians)."
        )

    signals = []
    for field, label in behavior.items():
        delta = (matched[field].to_numpy() - source[field].to_numpy())
        observed = delta[np.isfinite(delta)]
        if observed.size:
            higher = np.count_nonzero(observed > 0)
            lower = np.count_nonzero(observed < 0)
            direction = "higher" if higher >= lower else "lower"
            signals.append((max(higher, lower) / observed.size, label, direction))
    if signals:
        share, label, direction = max(signals)
        if share > 0.5:
            print(
                f"The most consistent shopping difference was {label}: "
                f"it was {direction} for the comparison customer in "
                f"{share:.0%} of pairs with both values recorded."
            )
        else:
            print("No shopping measure moved in the same direction in most pairs.")


def main():
    customers = load_customers()
    recency = customers["RECENCY"]
    response = customers["RESPONSE"]
    print("1. Customers who last bought more than 60 days ago")
    print("Comparison group: customers who bought within 60 days and accepted the last campaign.")
    compare(
        customers, recency.gt(60), recency.le(60) & response.eq(1),
        [("Days since last purchase", recency, "")], SHOPPING,
    )
    inactive_response = response[recency.gt(60)].dropna()
    if not inactive_response.empty:
        print(f"{inactive_response.eq(1).mean():.0%} of inactive customers with a recorded response accepted the last campaign.")

    total = customers[["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]].sum(
        axis=1, min_count=3
    )
    deals = customers["NUMDEALSPURCHASES"]
    valid = total.gt(0) & deals.ge(0) & deals.le(total)
    deal_share = deals.where(valid).div(total.where(valid))
    print("\n2. Customers who mostly buy on discount")
    print(
        "Discount share is deal purchases divided by total web, catalog and store "
        "purchases. Over half means mostly on discount. Under half is our proxy "
        "for mostly full price. Half-and-half and unusable counts are excluded."
    )
    compare(
        customers, deal_share.gt(0.5), deal_share.lt(0.5),
        [("Share of purchases on a deal", (100 * deal_share).round(1), "%")],
        {**SHOPPING, "RECENCY": "days since last purchase"},
    )
    print("\nThese are patterns in past records. The data do not show whether changing a behavior would improve campaign response.")


if __name__ == "__main__":
    main()
