"""Show the closest recorded comparisons for two outreach segments."""

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CHANNELS
from demo_marketing_04_flow import RESPONSE
from demo_marketing_06_justify import FIELDS


def closest_pair(source, peers):
    """Find the closest cross-group pair with complete matching fields."""
    source = source.dropna(subset=list(FIELDS))
    peers = peers.dropna(subset=list(FIELDS))
    if source.empty or peers.empty:
        print("There are too few complete records to make this comparison.")
        return None

    scaler = StandardScaler().fit(peers[list(FIELDS)])
    neighbors = NearestNeighbors(n_neighbors=1).fit(
        scaler.transform(peers[list(FIELDS)])
    )
    distances, positions = neighbors.kneighbors(scaler.transform(source[list(FIELDS)]))
    closest = distances[:, 0].argmin()
    left, right = source.iloc[closest], peers.iloc[positions[closest, 0]]
    print(f"Closest profiles among {len(source):,} customers and {len(peers):,} "
          f"comparison customers are on CSV lines {left.name} and {right.name}, respectively.")
    changes = [
        f"{label} ({left[field]:,.0f} vs {right[field]:,.0f})"
        for field, label in FIELDS.items()
        if left[field] != right[field]
    ]
    if changes:
        print("The shopping and campaign history differs only in " + ", ".join(changes) + ".")
    else:
        print("The two customers match on all four comparison measures.")
    return left, right


def main():
    customers = load_customers()
    customers["purchases"] = customers[list(CHANNELS)].sum(
        axis=1, min_count=len(CHANNELS)
    )
    print("What is the smallest difference between comparable customers?")
    print("We match on total purchases, days since the last purchase, days as a "
          "customer, and earlier offers accepted. Each measure is scaled to "
          "account for how much it varies among comparison customers.")
    print("CSV line numbers count the header as line 1.")

    print("\nWho still responds after more than two months without buying?")
    lapsed = customers.loc[customers["RECENCY"].gt(60)]
    responded = lapsed[RESPONSE].eq(1)
    pair = closest_pair(lapsed.loc[lapsed[RESPONSE].eq(0)], lapsed.loc[responded])
    if pair is not None:
        left, right = pair
        print(f"Line {left.name} passed on the last offer. Line {right.name} accepted it.")
    print(f"Overall, {responded.sum():,} of {lapsed[RESPONSE].isin([0, 1]).sum():,} "
          "customers with a known response accepted the offer in this group.")

    print("\nHow close are mostly-discount and mostly-full-price shoppers?")
    deals = customers["NUMDEALSPURCHASES+"]
    total = customers["purchases"]
    share = (deals / total.where(total.gt(0))).where(deals.between(0, total))
    customers = customers.assign(deals=deals, deal_share=share)
    print("Mostly means more than half. We use purchases without a recorded deal "
          "as a proxy for full-price purchases.")
    pair = closest_pair(customers.loc[share.gt(0.5)], customers.loc[share.lt(0.5)])
    if pair is not None:
        for row in pair:
            print(f"Line {row.name} used a deal on {row.deals:,.0f} of "
                  f"{row.purchases:,.0f} purchases ({row.deal_share:.1%}).")

    print("\nThese are observed comparisons. They show how close two customers "
          "can be and still behave differently.")


if __name__ == "__main__":
    main()
