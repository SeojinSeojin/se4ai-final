"""Compare each customer with their closest observed counterpart."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"

# Use a short profile with no campaign outcomes or discount-share inputs.
PROFILE = {
    "INCOME": ("Annual household income", ",.0f"),
    "AGE": ("Age in years", ".0f"),
    "KIDHOME": ("Children at home", ".0f"),
    "TEENHOME": ("Teens at home", ".0f"),
    "RECENCY": ("Days since last purchase", ".0f"),
    "MNTTOTAL": ("Recorded total spend", ",.0f"),
}
CHANNELS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    used_columns = [*PROFILE, *CHANNELS, "NUMDEALSPURCHASES+", "RESPONSE+"]
    for column in used_columns:
        customers[column] = pd.to_numeric(customers[column])
    return customers


def compare(customers, source_mask, reference_mask, title, source_name, reference_name,
            outcome, describe_outcome):
    print(f"\n{title}")
    columns = list(PROFILE)
    source_all = customers.loc[source_mask, columns]
    reference_all = customers.loc[reference_mask, columns]
    source = source_all.dropna()
    reference = reference_all.dropna()
    print(f"Compared {len(source):,} of {len(source_all):,} {source_name.lower()} "
          f"with {len(reference):,} of {len(reference_all):,} {reference_name.lower()} "
          "using complete profiles.")
    if source.empty or reference.empty:
        print("There are too few complete profiles to make this comparison.")
        return

    # Scale on the pooled eligible profiles so large-unit variables such as
    # income don't dominate. Manhattan distance adds the scaled absolute gaps.
    scaler = RobustScaler().fit(pd.concat([source, reference]))
    neighbors = NearestNeighbors(n_neighbors=1, metric="manhattan")
    neighbors.fit(scaler.transform(reference))
    distances, positions = neighbors.kneighbors(scaler.transform(source))
    matched = reference.iloc[positions[:, 0]]

    closest = int(np.argmin(distances[:, 0]))
    left = source.iloc[closest]
    right = matched.iloc[closest]
    print("\nSmallest observed gap between two customer profiles")
    print(f"  {'Profile detail':<27} {source_name:>23} {reference_name:>23}")
    for column, (label, spec) in PROFILE.items():
        print(f"  {label:<27} {format(left[column], spec):>23} "
              f"{format(right[column], spec):>23}")
    print(f"  {'Outcome':<27} {describe_outcome(outcome.loc[left.name]):>23} "
          f"{describe_outcome(outcome.loc[right.name]):>23}")
    differences = [
        f"{label.lower()} differed by {format(abs(right[column] - left[column]), spec)}"
        for column, (label, spec) in PROFILE.items()
        if left[column] != right[column]
    ]
    if differences:
        print("For this pair, " + " and ".join(differences) + ".")
    else:
        print("The two customers matched on all six profile details.")

    # Aggregate within pairs so the summary describes differences from lookalikes.
    median_gaps = np.median(matched.to_numpy() - source.to_numpy(), axis=0)
    strongest = int(np.argmax(np.abs(median_gaps / scaler.scale_)))
    label = PROFILE[columns[strongest]][0]
    gap = median_gaps[strongest]
    if gap:
        print(f"Across all matches, the largest typical profile difference after "
              f"adjusting for units was {label.lower()} "
              f"({abs(gap):,.1f} {'higher' if gap > 0 else 'lower'} "
              f"among {reference_name.lower()}, using the median paired difference).")
    else:
        print("Across all matches, the median paired difference was zero on every profile detail.")


def main():
    customers = load_customers()
    print("Each customer is matched to the closest customer in the comparison group.")
    print("A comparison customer can match more than once. These are observed associations.")

    lapsed = customers["RECENCY"] > 60
    response = customers["RESPONSE+"]
    compare(
        customers, lapsed & response.eq(0), lapsed & response.eq(1),
        "Customers who last bought more than 60 days ago",
        "Nonresponders", "Responders", response,
        lambda value: "Responded" if value == 1 else "Did not respond",
    )

    purchases = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    deals = customers["NUMDEALSPURCHASES+"]
    valid = purchases.gt(0) & deals.ge(0) & deals.le(purchases)
    deal_share = deals.where(valid).div(purchases.where(valid))
    print("\nA majority means more than half of recorded purchases. Purchases are "
          "summed across web, catalog and store.")
    print(f"Left out {deal_share.eq(0.5).sum():,} evenly split customers and "
          f"{(~valid).sum():,} customers with unavailable or inconsistent purchase shares.")
    compare(
        customers, deal_share.gt(0.5), deal_share.lt(0.5),
        "Customers who mostly buy on discount versus mostly at full price",
        "Mostly discount", "Mostly full price", deal_share,
        lambda value: f"{value:.1%} on discount",
    )


if __name__ == "__main__":
    main()
