"""Find the closest observed comparison customer for each customer in a group."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler


PROFILE = {
    "AGE": "age (years)",
    "INCOME": "household income",
    "KIDHOME": "children at home",
    "TEENHOME": "teens at home",
    "CUSTOMER_DAYS+": "time as a customer (days)",
    "NUMWEBVISITSMONTH+": "website visits per month",
    "PURCHASES": "total purchases",
    "MNTWINES": "wine spending",
}
CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]


def compare(data, source, reference, fields, outcome, outcome_label, multiplier=1):
    """Match with replacement and summarize the observed paired differences."""
    eligible = data.loc[source | reference, [*fields, outcome]].dropna()
    left = eligible.loc[source.reindex(eligible.index)]
    right = eligible.loc[reference.reindex(eligible.index)]
    if left.empty or right.empty:
        print("There are too few complete records to make this comparison.")
        return

    scaler = RobustScaler().fit(eligible[list(fields)])
    # An interquartile range of zero can occur for discrete household counts.
    # RobustScaler uses a scale of one for those columns.
    left_scaled = scaler.transform(left[list(fields)])
    right_scaled = scaler.transform(right[list(fields)])
    neighbors = NearestNeighbors(n_neighbors=1, metric="manhattan").fit(right_scaled)
    distances, indices = neighbors.kneighbors(left_scaled)
    matches = right.iloc[indices[:, 0]]
    gaps = matches[list(fields)].to_numpy() - left[list(fields)].to_numpy()
    median_gaps = np.median(gaps, axis=0)

    print(f"Matched {len(left):,} customers to their closest peers from "
          f"{len(right):,} comparison customers. Peers can be reused.")
    median_outcome = np.median(
        (matches[outcome].to_numpy() - left[outcome].to_numpy()) * multiplier
    )
    if outcome != "RESPONSE+":
        print(f"The typical matched peer had a {abs(median_outcome):.1f} "
              "percentage-point lower share of purchases on deal.")

    ranked = np.argsort(-np.abs(median_gaps / scaler.scale_), kind="stable")
    differences = [
        f"{abs(median_gaps[i]):,.1f} {'more' if median_gaps[i] > 0 else 'less'} "
        f"in {fields[list(fields)[i]]}"
        for i in ranked if median_gaps[i] != 0
    ]
    if differences:
        print("The largest typical profile shifts toward the matched peers were "
              + " and ".join(differences[:2]) + ".")
    else:
        print("The median paired difference was zero for every matching field.")

    closest = int(np.argmin(distances[:, 0]))
    changed = [
        f"{label} {left.iloc[closest][name]:,.1f} to {matches.iloc[closest][name]:,.1f}"
        for i, (name, label) in enumerate(fields.items()) if gaps[closest, i] != 0
    ]
    print("In the closest observed pair, " +
          (", ".join(changed) if changed else "all matching fields were identical") + ".")
    print(f"{outcome_label} for that pair went from "
          f"{left.iloc[closest][outcome] * multiplier:g} to "
          f"{matches.iloc[closest][outcome] * multiplier:g}.")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    data = pd.read_csv(path, na_values="?")
    numeric = [name for name in data if name[0].isupper() and not name.endswith("X")]
    data[numeric] = data[numeric].apply(pd.to_numeric)
    data["PURCHASES"] = data[CHANNELS].sum(axis=1, min_count=len(CHANNELS))

    print("Each customer is compared with the closest actual peer. Closeness is "
          "the sum of absolute profile gaps, scaled by each field's usual spread "
          "(its middle 50% where available). The group-defining outcomes are "
          "excluded from matching. These are observed differences between customers.")
    print("\n1. Who still responds after more than 60 days without a purchase?")
    dormant = data["RECENCY"].gt(60)
    responded = data["RESPONSE+"].eq(1)
    print(f"{(dormant & responded).sum():,} of {dormant.sum():,} customers past "
          "60 days accepted the latest campaign. The comparison keeps both "
          "groups past 60 days and matches on days since purchase as well.")
    compare(data, dormant & data["RESPONSE+"].eq(0), dormant & responded,
            {**PROFILE, "RECENCY": "days since last purchase"},
            "RESPONSE+", "Campaign response (0 = no, 1 = yes)")

    print("\n2. How do mostly-discount shoppers compare with mostly-full-price shoppers?")
    deals = data["NUMDEALSPURCHASES+"]
    total = data["PURCHASES"]
    valid = total.gt(0) & deals.ge(0) & deals.le(total)
    share = deals.div(total.where(valid))
    data["DEAL_SHARE"] = share
    print("Deal share is deal purchases divided by all web, catalog and store "
          "purchases. Above half means mostly on deal and below half means "
          "mostly full price. A 50/50 split or an unusable count is excluded.")
    compare(data, share.gt(0.5), share.lt(0.5),
            {**PROFILE, "RECENCY": "days since last purchase"},
            "DEAL_SHARE", "Percentage of purchases on deal", multiplier=100)


if __name__ == "__main__":
    main()
