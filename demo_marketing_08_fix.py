"""Find the smallest observed differences between comparable customer records."""

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE
from demo_marketing_06_justify import FEATURES, PLAIN_NAMES, PURCHASES

DEALS = "NUMDEALSPURCHASES+"


def compare(first, second, details):
    """Match each first-group customer to the closest comparison record."""
    first = first.dropna(subset=FEATURES)
    second = second.dropna(subset=FEATURES)
    if first.empty or second.empty:
        print("  There are too few complete records to make this comparison.")
        return

    scale = StandardScaler().fit(pd.concat([first[FEATURES], second[FEATURES]]))
    neighbors = NearestNeighbors(n_neighbors=1).fit(scale.transform(second[FEATURES]))
    distances, positions = neighbors.kneighbors(scale.transform(first[FEATURES]))
    matches = second.iloc[positions[:, 0]]
    closest = distances[:, 0].argmin()
    left, right = first.iloc[closest], matches.iloc[closest]

    print(f"  Matched each of {len(first):,} customers to the closest of "
          f"{len(second):,} comparison customers. A comparison customer can match more than once.")
    print(f"  Closest pair (CSV lines {left.name + 2} and {right.name + 2}, header on line 1).")
    print(f"  {details(left, right)}")
    for field in FEATURES:
        if left[field] != right[field]:
            print(f"    {PLAIN_NAMES[field]} went from {left[field]:,.0f} to {right[field]:,.0f}.")
    if left[FEATURES].equals(right[FEATURES]):
        print("    All five matching measures were identical.")

    # Pair records by position because comparison customers can be reused.
    gaps = matches[FEATURES].reset_index(drop=True) - first[FEATURES].reset_index(drop=True)
    print("  Across all matches, the median gaps on the five measures were "
          + ", ".join(f"{PLAIN_NAMES[field].lower()} {gap:+,.1f}"
                      for field, gap in gaps.median().items()) + ".")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers[PURCHASES] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))

    measures = ", ".join(PLAIN_NAMES[field].lower() for field in FEATURES)
    print(f"To find the closest records, we compare {measures}. "
          "Each measure is scaled by how much it varies across the two groups.")

    print("\nWhat is the smallest difference between lapsed customers who did and didn't respond?")
    print("  We use more than 60 days since the last purchase and compare customers "
          "who did and didn't respond to the recorded campaign within that same lapsed group.")
    lapsed = customers.loc[customers["RECENCY"].gt(60)]
    compare(lapsed.loc[lapsed[RESPONSE].eq(0)], lapsed.loc[lapsed[RESPONSE].eq(1)],
            lambda left, right: "The first customer didn't respond. The second did.")

    print("\nWhat is the smallest difference between mostly discount and mostly full-price shoppers?")
    print("  We count purchases across web, catalog and stores. We treat more than half "
          "on a deal as mostly discount and less than half as mostly full-price. "
          "We leave out ties, zero purchases and inconsistent purchase counts.")
    deals, total = customers[DEALS], customers[PURCHASES]
    share = deals.where(deals.ge(0) & deals.le(total)).div(total.where(total.gt(0)))
    compare(customers.loc[share.gt(0.5)], customers.loc[share.lt(0.5)],
            lambda left, right: f"Deal purchases went from {left[DEALS]:g} of "
            f"{left[PURCHASES]:g} ({share.at[left.name]:.0%}) to {right[DEALS]:g} of "
            f"{right[PURCHASES]:g} ({share.at[right.name]:.0%}).")

    print("\nThese are differences between past customers. "
          "Whether a change in outreach would affect response or shopping is unknown.")


if __name__ == "__main__":
    main()
