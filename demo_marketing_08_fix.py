"""Compare customers with their closest observed counterparts in the CSV."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


PROFILE_LABELS = {
    "AGE": "age (years)",
    "INCOME": "recorded income",
    "KIDHOME": "children at home",
    "TEENHOME": "teenagers at home",
    "CUSTOMER_DAYS+": "days as a customer",
    "RECENCY": "days since last purchase",
    "ORDERS": "total purchases",
    "NUMWEBVISITSMONTH+": "monthly website visits",
}
CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
DEALS = "NUMDEALSPURCHASES+"
RESPONSE = "RESPONSE+"


def closest_matches(data, source_mask, comparison_mask, fields):
    """Find each source row's nearest comparison row on the selected profile."""
    source = data.loc[source_mask]
    comparison = data.loc[comparison_mask]
    if source.empty or comparison.empty:
        print("There are no eligible records on one or both sides of this comparison.")
        return None

    profiles = data.loc[source_mask | comparison_mask, fields].dropna(axis=1, how="all")
    imputed = SimpleImputer(strategy="median").fit_transform(profiles)
    scaler = StandardScaler()
    scaled = pd.DataFrame(scaler.fit_transform(imputed), index=profiles.index)
    model = NearestNeighbors(n_neighbors=1, metric="manhattan")
    model.fit(scaled.loc[comparison.index])
    distances, positions = model.kneighbors(scaled.loc[source.index])
    matches = comparison.iloc[positions[:, 0]]
    best = int(distances[:, 0].argmin())

    print(f"Matched each of {len(source):,} records to the closest of "
          f"{len(comparison):,} comparison records. A record can be matched more than once.")
    left, right = source.iloc[best], matches.iloc[best]
    print(f"Closest pair overall: CSV records {left.name + 1:,} and {right.name + 1:,} "
          "(counting from the first data row).")
    differences = []
    for field in profiles:
        before, after = left[field], right[field]
        if pd.notna(before) and pd.notna(after) and before != after:
            differences.append(f"{PROFILE_LABELS[field]} {before:,.0f} vs. {after:,.0f}")
        elif pd.isna(before) or pd.isna(after):
            differences.append(f"{PROFILE_LABELS[field]} missing on one or both sides")
    if differences:
        print("Profile differences in that pair: " + "; ".join(differences) + ".")
    else:
        print("The pair has the same recorded values on every matching field.")

    gaps = matches[profiles.columns].to_numpy() - source[profiles.columns].to_numpy()
    median_gaps = np.nanmedian(gaps, axis=0)
    strongest = np.argsort(-np.abs(median_gaps / scaler.scale_))
    shifts = [
        f"{PROFILE_LABELS[profiles.columns[i]]} {median_gaps[i]:+,.1f}"
        for i in strongest[:3]
        if np.isfinite(median_gaps[i]) and median_gaps[i] != 0
    ]
    if shifts:
        print("Largest typical differences across the matched pairs "
              "(comparison minus first group, using the median): " + "; ".join(shifts) + ".")
    else:
        print("The median difference is zero on every matching field.")
    return left, right


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    data = pd.read_csv(path, na_values="?")
    data = data.loc[:, ~data.columns.str.endswith("X")]
    numeric = [name for name in data if name[0].isupper()]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    data = data.drop_duplicates().copy()
    data["ORDERS"] = data[CHANNELS].sum(axis=1, min_count=len(CHANNELS))

    print("Customer comparisons for Sam")
    print("Identical records count once. Matches use age, income, household size by age "
          "group, customer tenure, purchase count, website visits, and days since last "
          "purchase. Fields are scaled so their units don't determine the match.")

    print("\n1. Customers who last bought more than 60 days ago")
    lapsed = data["RECENCY"].gt(60)
    responders = lapsed & data[RESPONSE].eq(1)
    nonresponders = lapsed & data[RESPONSE].eq(0)
    print(f"{responders.sum():,} of {(responders | nonresponders).sum():,} lapsed records "
          "show a response to the last campaign.")
    pair = closest_matches(data, nonresponders, responders, list(PROFILE_LABELS))
    if pair is not None:
        print("The first customer did not respond to the last campaign. The second did.")

    print("\n2. Customers who mostly buy on discount")
    print("A majority means more than half of recorded purchases. Total purchases "
          "are the sum of web, catalog and store purchases. We treat purchases "
          "without a recorded deal as full price.")
    orders = data["ORDERS"]
    deals = data[DEALS]
    valid = orders.gt(0) & deals.ge(0) & deals.le(orders)
    discount_share = deals / orders.where(valid)
    print(f"Excluded {(~valid).sum():,} records with missing or inconsistent counts "
          f"or no purchases, and {discount_share.eq(0.5).sum():,} with an even split.")
    pair = closest_matches(data, discount_share.gt(0.5), discount_share.lt(0.5),
                           list(PROFILE_LABELS))
    if pair is not None:
        left, right = pair
        print(f"In the closest pair, the first customer bought on deal "
              f"{left[DEALS]:.0f} times out of {left['ORDERS']:.0f} "
              f"({discount_share[left.name]:.0%}). The second bought on deal "
              f"{right[DEALS]:.0f} times out of {right['ORDERS']:.0f} "
              f"({discount_share[right.name]:.0%}).")

    print("\nThese are comparisons of past behavior. Use them to inform outreach tests.")


if __name__ == "__main__":
    main()
